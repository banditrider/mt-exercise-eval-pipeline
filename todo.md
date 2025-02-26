# Must

- [x] Evaluation of metrics with multiple inputs from dataset
    - [x] Evaluation of metrics with multiple techniques
- [x] Implement Metric: Simple solution verification (LLM returns directly if solution is correct or not)
    - [x] Implement solution checking for numerical exercises with o3-mini
    - [x] Implement solution checking for radiobutton exercises with o3-mini
- [ ] Fix problematic evaluation of metrics
    - [ ] Expected Bloom level:
        - [ ] Fix prompt template to use string type score
        - [ ] Update metric definition to clearly state that the Bloom level refers to what kind of Bloom level is needed for SOLVING the generated exercise according the the chat hsitory, not what cognitive level is required in GENERATING the exercise.
        - [ ] expected-bloom-level/expert/kortemeyer	236	(2-4) available - other nAs? -> Include
    - [ ] expected-student-difficulty-levels: Different scale (1-5; -1 ratings)
    - [ ] exercise difficulty level - look at it?
    - [x] expected-student-difficulty-level: Why only 186 samples? Invalids/nAs? -> nAs were excluded from loading human dfataset; str and numeric_str were differentiated
    - [ ] llm-solution-is-correct: Check discrepancies - are those the exercises with missing solutions?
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
