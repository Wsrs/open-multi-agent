/**
 * Contract Review Pipeline with Task DAG
 *
 * Demonstrates OMA's task DAG with per-task retry and failure isolation on a
 * document-processing pipeline. The four tasks form a diamond DAG:
 *
 *   Task 1: Extract Clauses
 *       ├── Task 2: Compliance Check  (depends on Task 1)
 *       └── Task 3: Executive Summary (depends on Task 1)
 *              └── Task 4: Final Report (depends on Task 2 + Task 3)
 *
 * Task 2 and Task 3 run in parallel once Task 1 completes. Each task retries
 * on failure with exponential backoff. The `onProgress` callback logs every
 * `task_retry` event with attempt number and task id.
 *
 * Forced-failure mode:
 *   Set `FORCE_FAIL=task2` (or `task3`) to deterministically fail that task's
 *   first attempt via a `beforeRun` hook, proving retry fires at least once.
 *
 * Run:
 *   npx tsx examples/cookbook/contract-review-dag.ts
 *
 * With forced failure:
 *   FORCE_FAIL=task2 npx tsx examples/cookbook/contract-review-dag.ts
 *
 * Prerequisites:
 *   ANTHROPIC_API_KEY env var must be set.
 */

import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { OpenMultiAgent } from '../../src/index.js'
import type { AgentConfig, BeforeRunHookContext, OrchestratorEvent, Task } from '../../src/types.js'

// ---------------------------------------------------------------------------
// Load the contract fixture
// ---------------------------------------------------------------------------

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const CONTRACT_TEXT = readFileSync(
  path.join(__dirname, '../fixtures/sample-contract.txt'),
  'utf-8',
)

// ---------------------------------------------------------------------------
// Forced-failure support
// ---------------------------------------------------------------------------

const FORCE_FAIL = process.env['FORCE_FAIL']?.toLowerCase()

/**
 * Build a `beforeRun` hook that throws on the first invocation when
 * `FORCE_FAIL` matches the given `taskTag` (e.g. 'task2'). The hook uses
 * a closure counter so that the second invocation (the retry) succeeds.
 */
function makeForceFailHook(
  taskTag: string,
): ((ctx: BeforeRunHookContext) => BeforeRunHookContext) | undefined {
  if (FORCE_FAIL !== taskTag) return undefined
  let calls = 0
  return (ctx: BeforeRunHookContext) => {
    calls++
    if (calls === 1) {
      throw new Error(`[FORCE_FAIL] Simulated transient failure for ${taskTag} (attempt ${calls})`)
    }
    return ctx
  }
}

// ---------------------------------------------------------------------------
// Agents
// ---------------------------------------------------------------------------

const clauseExtractor: AgentConfig = {
  name: 'clause-extractor',
  model: 'claude-sonnet-4-6',
  systemPrompt: `You are a legal document analyst. Given a contract, extract each
clause as a structured list. For each clause output:
- clause_number (e.g. "1", "2")
- title (short name)
- summary (1-2 sentences describing what it covers)
- key_terms (list of notable terms, thresholds, or deadlines)

Output as a well-formatted Markdown list. Be thorough — every numbered section
in the contract must appear in your output.`,
  maxTurns: 2,
  temperature: 0.2,
}

const complianceChecker: AgentConfig = {
  name: 'compliance-checker',
  model: 'claude-sonnet-4-6',
  systemPrompt: `You are a compliance reviewer. Given extracted contract clauses,
analyze each for potential risks:
- Missing standard protections (e.g. no liability cap, vague termination)
- Clauses that are unusually one-sided
- Data protection gaps (especially GDPR, encryption standards)
- Ambiguous language that could lead to disputes

For each flagged clause, output:
- clause_number
- risk_level: "high" | "medium" | "low"
- issue: describe the concern
- recommendation: suggested improvement

Output as Markdown. If no issues are found for a clause, omit it.`,
  maxTurns: 2,
  temperature: 0.3,
  beforeRun: makeForceFailHook('task2'),
}

const summaryWriter: AgentConfig = {
  name: 'summary-writer',
  model: 'claude-sonnet-4-6',
  systemPrompt: `You are an executive summary writer. Given extracted contract
clauses, produce a concise executive summary (200-300 words) covering:
1. Parties and purpose
2. Key financial terms
3. Critical deadlines
4. Notable protections and their adequacy
5. Overall assessment (favorable / neutral / unfavorable for the client)

Write in professional prose suitable for a C-level audience. No bullet points.`,
  maxTurns: 2,
  temperature: 0.4,
  beforeRun: makeForceFailHook('task3'),
}

const notifier: AgentConfig = {
  name: 'notifier',
  model: 'claude-sonnet-4-6',
  systemPrompt: `You compile a final contract review report in Markdown. You receive
a compliance check and an executive summary from other agents. Merge them into
a single document with the following structure:

# Contract Review Report

## Executive Summary
(paste the summary)

## Compliance Findings
(paste the compliance results)

## Recommended Actions
(synthesize 3-5 concrete next steps based on the compliance findings)

## Conclusion
(2-3 sentence overall verdict)

Do not invent findings — only use what was provided.`,
  maxTurns: 2,
  temperature: 0.3,
}

// ---------------------------------------------------------------------------
// Progress handler — tracks task_retry events and parallel timing
// ---------------------------------------------------------------------------

const taskStartTimes = new Map<string, number>()
let retryObserved = false

function handleProgress(event: OrchestratorEvent): void {
  const ts = new Date().toISOString().slice(11, 23)

  switch (event.type) {
    case 'task_start': {
      taskStartTimes.set(event.task ?? '', Date.now())
      const task = event.data as Task | undefined
      console.log(`[${ts}] TASK START    "${task?.title ?? event.task}" (agent: ${event.agent})`)
      break
    }
    case 'task_complete': {
      const startMs = taskStartTimes.get(event.task ?? '')
      const elapsed = startMs ? Date.now() - startMs : 0
      console.log(`[${ts}] TASK DONE     "${event.task}" in ${elapsed}ms`)
      break
    }
    case 'task_retry': {
      retryObserved = true
      const d = event.data as { attempt: number; maxAttempts: number; error: string; nextDelayMs: number }
      console.log(`[${ts}] TASK RETRY    "${event.task}" — attempt ${d.attempt}/${d.maxAttempts}, next in ${d.nextDelayMs}ms`)
      console.log(`               error: ${d.error.slice(0, 150)}`)
      break
    }
    case 'agent_start':
      console.log(`[${ts}] AGENT START   ${event.agent}`)
      break
    case 'agent_complete':
      console.log(`[${ts}] AGENT DONE    ${event.agent}`)
      break
    case 'error': {
      console.error(`[${ts}] ERROR         task="${event.task}" agent=${event.agent}`)
      break
    }
  }
}

// ---------------------------------------------------------------------------
// Orchestrator + team
// ---------------------------------------------------------------------------

const orchestrator = new OpenMultiAgent({
  defaultModel: 'claude-sonnet-4-6',
  maxConcurrency: 2, // Task 2 + Task 3 can run in parallel
  onProgress: handleProgress,
})

const team = orchestrator.createTeam('contract-review', {
  name: 'contract-review',
  agents: [clauseExtractor, complianceChecker, summaryWriter, notifier],
  sharedMemory: true,
})

// ---------------------------------------------------------------------------
// Task DAG definition
// ---------------------------------------------------------------------------

const tasks = [
  {
    title: 'Extract Clauses',
    description: `Extract all clauses from the following contract text into a structured list.

${CONTRACT_TEXT}

For each clause, output: clause_number, title, summary, and key_terms.`,
    assignee: 'clause-extractor',
    maxRetries: 2,
    retryDelayMs: 500,
    retryBackoff: 2,
  },
  {
    title: 'Compliance Check',
    description: `Review the extracted clauses from shared memory and flag any compliance risks.
The contract text for additional context:
${CONTRACT_TEXT}

Analyze every clause for risks and output your findings in Markdown.`,
    assignee: 'compliance-checker',
    dependsOn: ['Extract Clauses'],
    maxRetries: 2,
    retryDelayMs: 500,
    retryBackoff: 2,
  },
  {
    title: 'Executive Summary',
    description: `Read the extracted clauses from shared memory and produce an executive summary.
The contract text for additional context:
${CONTRACT_TEXT}

Write a 200-300 word executive summary in professional prose.`,
    assignee: 'summary-writer',
    dependsOn: ['Extract Clauses'],
    maxRetries: 2,
    retryDelayMs: 500,
    retryBackoff: 2,
  },
  {
    title: 'Final Report',
    description: `Compile the compliance findings and executive summary from shared memory
into a final Markdown report. Include recommended actions and a conclusion.`,
    assignee: 'notifier',
    dependsOn: ['Compliance Check', 'Executive Summary'],
    maxRetries: 1,
    retryDelayMs: 1000,
    retryBackoff: 2,
  },
]

// ---------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------

console.log('Contract Review Pipeline (Task DAG + Retry)')
console.log('='.repeat(60))
console.log()
console.log('DAG:  Extract Clauses')
console.log('        ├── Compliance Check  (retry: 2)')
console.log('        └── Executive Summary (retry: 2)')
console.log('              └── Final Report (depends on both)')
console.log()
if (FORCE_FAIL) {
  console.log(`FORCE_FAIL=${FORCE_FAIL} — first attempt will be forced to fail via beforeRun hook`)
  console.log()
}
console.log('='.repeat(60))
console.log()

const result = await orchestrator.runTasks(team, tasks)

// ---------------------------------------------------------------------------
// Parallel execution assertion
// ---------------------------------------------------------------------------

// The 2nd and 3rd started tasks should be Compliance Check and Executive
// Summary — assert they started within 500ms of each other.
const startTimesArray = [...taskStartTimes.entries()]
  .sort((a, b) => a[1] - b[1])

if (startTimesArray.length >= 3) {
  const task2Start = startTimesArray[1]![1]
  const task3Start = startTimesArray[2]![1]
  const delta = Math.abs(task2Start - task3Start)
  console.log('\n' + '='.repeat(60))
  console.log('Parallel Execution Check')
  console.log(`  Task 2 start: ${new Date(task2Start).toISOString().slice(11, 23)}`)
  console.log(`  Task 3 start: ${new Date(task3Start).toISOString().slice(11, 23)}`)
  console.log(`  Delta: ${delta}ms`)
  if (delta <= 500) {
    console.log('  PASS: Tasks 2 and 3 started within 500ms of each other (parallel confirmed)')
  } else {
    console.log('  WARN: Tasks 2 and 3 did not start within 500ms — expected parallel execution')
  }
}

// ---------------------------------------------------------------------------
// Force-fail assertion
// ---------------------------------------------------------------------------

if (FORCE_FAIL) {
  console.log()
  if (retryObserved) {
    console.log(`PASS: FORCE_FAIL=${FORCE_FAIL} triggered at least one task_retry event`)
  } else {
    console.error(`FAIL: FORCE_FAIL=${FORCE_FAIL} was set but no task_retry event was observed`)
    process.exit(1)
  }
}

// ---------------------------------------------------------------------------
// Summary
// ---------------------------------------------------------------------------

console.log('\n' + '='.repeat(60))
console.log('Pipeline Complete')
console.log('='.repeat(60))
console.log()
console.log(`Overall success: ${result.success}`)
console.log(`Tokens — input: ${result.totalTokenUsage.input_tokens}, output: ${result.totalTokenUsage.output_tokens}`)

console.log('\nPer-agent results:')
for (const [name, r] of result.agentResults) {
  const icon = r.success ? 'OK  ' : 'FAIL'
  console.log(`  [${icon}] ${name}`)
}

// Print final report if available
const notifierResult = result.agentResults.get('notifier')
if (notifierResult?.success) {
  console.log('\n' + '='.repeat(60))
  console.log('FINAL CONTRACT REVIEW REPORT')
  console.log('='.repeat(60))
  console.log()
  console.log(notifierResult.output)
  console.log()
  console.log('-'.repeat(60))
}

console.log('\nDone.')
