# Must

- [x] Evaluation of metrics with multiple inputs from dataset
    - [x] Evaluation of metrics with multiple techniques
- [x] Implement Metric: Simple solution verification (LLM returns directly if solution is correct or not)
    - [x] Implement solution checking for numerical exercises with o3-mini
    - [x] Implement solution checking for radiobutton exercises with o3-mini
- [ ] Fix problematic evaluation of metrics
    - [ ] Expected Bloom level:
        - [x] Fix prompt template to use string type score -> v002 prompts
        - [x] Update metric definition to clearly state that the Bloom level refers to what kind of Bloom level is needed for SOLVING the generated exercise according the the chat hsitory, not what cognitive level is required in GENERATING the exercise. + Fixed by fixing rating type as str for reasoning prompt; and included the rating scale in the prompt (was missing/unhelpful before)
        - [x] expected-bloom-level/expert/kortemeyer	236	(2-4) available - other nAs? -> Included now
    - [x] expected-student-difficulty-levels: Different scale (1-5; -1 ratings) -> Fixed by fixing rating type as str for reasoning prompt; and included the rating scale in the prompt (was missing/unhelpful before)
    - [x] exercise difficulty level - look at it?
    - [x] expected-student-difficulty-level: Why only 186 samples? Invalids/nAs? -> nAs were excluded from loading human dfataset; str and numeric_str were differentiated
    - [ ] llm-solution-is-correct: Check discrepancies - are those the exercises with missing solutions?
    - [x] For all metrics and prompts: Add metric definition to prompt v002 (was missing before)
- [ ] Rerun skipped tasks
- [ ] Include Overall Precision/Recall in Agreement Report; Sort by f1
- [ ] Evaluate student feedback - avg
- [ ] Rerunning failed tasks


# Should

- [ ] Implement Missing Metrics
    - [ ] Calculate gap metrics
    - [ ] Include llm-solution-generated
- [ ] More sophisticated solution verification: LLM solves task, check for solution correctness comes afterwards. Especially for MCQ exercises.
- [ ] Calculate and analyze gap metrics
- [x] Get reasoning versions of exercise only prompts to work
- [ ] Metric eval improvements
    - [ ] Solution generation: Improve instructions for mcq exercises.

# Want




# Won't

- [ ] Improve the skipped exercises by answer_type reporting (and probably should also be handled via exception and then show specific "skipped because of answer_type" message) Current implementation just shows number of skipped exercises, that's misleading:

```
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation - Summary of skipped exercises by answer type:
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation -   - numerical: 20 exercises skipped
19:58:01 - WARNING - exercise_eval.src.utils.evaluation - run_evaluation -   - radio_button: 15 exercises skipped
```
