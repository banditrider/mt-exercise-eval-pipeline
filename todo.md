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
    - [ ] Solution generation: Improve instructions for mcq exercises.
- [ ] Evaluate student feedback

# Should

- [ ] More sophisticated solution verification: LLM solves task, check for solution correctness comes afterwards. Especially for MCQ exercises.
- [ ] Calculate and analyze gap metrics
- [ ] Get reasoning versions of exercise only prompts to work

# Want

- [ ] Rerunning failed tasks


# Won't
