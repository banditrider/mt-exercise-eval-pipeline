# Must


- [x] **LLM Solution is correct - filter out the ones that don't have a solution or only apply to one answer_type** -> filtering done earlier
- [ ] BUG: aggregator only filters by llm_solution_generated for human annotations - somehow for the others it doesn't work (ai_solution_generated seems to be set to true)
        --> Current workaround: Separate script to filter aggregation script.
- [x] Evaluation of metrics with multiple inputs from dataset
    - [x] Evaluation of metrics with multiple techniques
- [x] Implement Metric: Simple solution verification (LLM returns directly if solution is correct or not)
    - [x] Implement solution checking for numerical exercises with o3-mini
    - [x] Implement solution checking for radiobutton exercises with o3-mini
- [x] Fix problematic evaluation of metrics
    - [x] Expected Bloom level:
        - [x] Fix prompt template to use string type score -> v002 prompts
        - [x] Update metric definition to clearly state that the Bloom level refers to what kind of Bloom level is needed for SOLVING the generated exercise according the the chat hsitory, not what cognitive level is required in GENERATING the exercise. + Fixed by fixing rating type as str for reasoning prompt; and included the rating scale in the prompt (was missing/unhelpful before)
        - [x] expected-bloom-level/expert/kortemeyer	236	(2-4) available - other nAs? -> Included now
    - [x] expected-student-difficulty-levels: Different scale (1-5; -1 ratings) -> Fixed by fixing rating type as str for reasoning prompt; and included the rating scale in the prompt (was missing/unhelpful before)
    - [x] exercise difficulty level - look at it?
    - [x] expected-student-difficulty-level: Why only 186 samples? Invalids/nAs? -> nAs were excluded from loading human dfataset; str and numeric_str were differentiated
    - [ ] llm-solution-is-correct: Check discrepancies - are those the exercises with missing solutions?
    - [x] For all metrics and prompts: Add metric definition to prompt v002 (was missing before)
- [ ] Rerun skipped & failed tasks
    - [x] Build a continuation functionality (based on successful_tasks.jsonl - diff with full task list - calculated in the beginning)
    - [x] Rerun and skipped and failed tasks
    - [x] Merge them into the original run folders -> only the big run with 90 failed tasks
- [x] Evaluate student feedback - avg


# Should
- [x] Rerun ecpexted bloom levels and difficulty levels with more aggressive 'na' instructions (should more aggressively vote for nA).
- [ ] Do anwer_type and solution_available filtering already in aggregeation, not in analysis. Only do the same job once, as early as possible.
- [ ] Implement Missing Metrics
    - [ ] Calculate gap metrics
    - [ ] Include llm-solution-generated
- [x] Get reasoning versions of exercise only prompts to work


# Want
- [ ] Include Student ID in Score entries for aggregation.
- [ ] Analysis by study date?
- [ ] Metric eval improvements
    - [ ] Solution generation: Improve instructions for mcq exercises.
- [ ] More sophisticated solution verification: LLM solves task, check for solution correctness comes afterwards. Especially for MCQ exercises.
- [ ] Rebuild aggregation to create individual score entries in one file (similar to current analyze score implementation)
- [ ] Fix: evaluation_stats.json in output runs


# Won't

- [ ] Improve the skipped exercises by answer_type reporting (and probably should also be handled via exception and then show specific "skipped because of answer_type" message) Current implementation just shows number of skipped exercises, that's misleading:

```
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation - Summary of skipped exercises by answer type:
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation -   - numerical: 20 exercises skipped
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation -   - radio_button: 15 exercises skipped
```

- [ ] Make sure run evaluation paramterers passed via cmd line are handled correctly - or just remove the config via command line
- [ ] Refactor run_evaluation_with_task_ids in evaluation.py:
    - [ ] Split up run_evaluation_with_task_ids into multiple functions and wrap different loops with different progrss bars.
    - [ ] Currently, the big progress bar includes also data prep which is not necessary.
    - [ ] Also, grouping by exercise is not necessary and the progress bar should show progress for each individual task.
    - [ ] No exercise validation at this place. Do this while collecting tasks.
- [ ] Continue task functionality; use planned_tasks.txt if available for diff with successful_tasks.jsonl
- [ ] Correlation between user study data and averages of exert evals per study date.
- [ ] Score Entry should probably be a pydantic class
