// The shared task list. "tests" counts different questions, "right" the correct answers, "tokens" what Claude wrote.
// These five come from the pilot in Section 3.2 of the paper (Claude Opus 5.5, one run at each level).
const AskWattTasks = [
  { type: "Grammar", task: "Correct this sentence: She go to school every day.", low: 69, medium: 56, max: 138 },
  { type: "Percent", task: "What is 15% of 80?", low: 48, medium: 27, max: 82 },
  { type: "Translate", task: "Translate “Good morning, how are you?” into Spanish.", low: 97, medium: 91, max: 200 },
  { type: "Convert", task: "Convert 5 miles to kilometers", low: 60, medium: 77, max: 121 },
  { type: "Sort", task: "Put these names in alphabetical order: Maria, Ben, Zoe, Alex", low: 17, medium: 43, max: 54 },
].map(({ type, task, ...t }) => ({ type, task, model: "Claude Opus 5.5",
  levels: Object.fromEntries(Object.entries(t).map(([l, tokens]) => [l, { tests: 1, right: 1, tokens }])) }));
