# Lab log

Short entries for my weekly planner, newest first. The fuller record is in
[`journal/LEARNING_LOG.md`](journal/LEARNING_LOG.md).

```
Lab log 2026-12-13
Hours: 1.5 (course focus timer, plus some work away from the course)
Did: The Examined Machine, Unit 1, lesson 1 "Booleans and conditionals" (tutorial, all cards). Ran and changed the cells, did the Try its, and used the Ask panel for the first time (4 questions). Wrote a first "in my own words" answer.
Can explain now: True/False, comparisons, = vs ==, and/or/not, if/elif/else, why the order of if/elif matters (narrowest question first), def/return. Covered today; not yet tested in the exercise.
Still shaky: my first own-words draft called a boolean a function. It is a value (True or False); a comparison makes it and if uses it. Needed help to see that the elif Try it wanted me to break the code on purpose.
Stopped at: Unit 1, lesson 1 tutorial, last card ("Before the exercise"). Next: the lesson 1 exercise.
Blank-page task: not yet.
Questions for Bob: I learn better when I watch someone explain and show it first. Could each lesson start with a short video?
```

```
Lab log 2026-12-07
Hours: 3.5 (6:00 to 9:30 pm)
Did: Notebook 0005 (valence compass), with Claude explaining each line. Reran the earlier cells, then typed 5 new cells: the test sentence's arrows ([9, 768]), one compass score per token, a token check for 15 test words I picked (5 positive, 5 negative, 5 neutral), a score for each word, and group averages with my first functions. Read summaries of Anthropic's Dec 3 interpretability priorities update and of Berg & Kaiser, "Language Models Act on Hidden Valence". Claude built an annotated diagram of the notebook (docs/notebook_0005_guide.html).
Results: " adore" scored highest (+9.06) and " despise" lowest (-12.69); I predicted both. Group averages: positive +2.06, neutral -4.97, negative -12.03. All negatives were clearly below the neutral words; the positives overlapped them (" bliss", " admiration").
Can explain now: tensor and shape, dot product as a score along a direction, unit vector, [0, -1] vs [0], what a sparse autoencoder does, list, for loop, function and return. Covered today; not yet tested on teaching back.
Still shaky: Python details (.item(), indents, functions); why neutral words sit at -5 rather than 0; why the positive end is weaker.
Stopped at: notebook 0005, after the "average each group" cell.
Blank-page task: not yet. I didn't know the term: it means writing code from an empty cell without hints.
Questions for Bob: none. Moving to the new study course built tonight in another session.
```

```
Lab log 2026-11-28
Hours: 5
Did: Neural Breakdown with AVB, video 1 "The Science of Neural Networks (Intro to Mechanistic Interpretability)", 0:00 to 15:00, with two pages of handwritten notes. Asked lab Claude about the terms I got stuck on. Used two interactive demos (cat/car activation vector; one layer of six neurons). Project setup: started a learning log, named the project The Examined Machine, pushed to GitHub. No notebooks, no code typed.
Can explain now: neuron, layer, activation strength, dot product, W·x + b then ReLU, monosemantic vs polysemantic, activation vector. These are defined correctly in my notes. I have not yet been tested on teaching them back.
Still shaky: what the bias does; linear transformation ("movement of space"); linear combination (I mixed it up with area/determinant); why ReLU makes superposition possible (not reached yet).
Stopped at: video 1 at 15:02, section "Antipodal pairs" (start of superposition).
Blank-page task: not yet. None was set.
Questions for Bob: Please shape the weekly plans around the AVB series (videos, its free book at mechinterp.neuralavb.com, and its 01-superposition toy experiments). I learn best with pictures and interactive demos. Add one small blank-page task per week.
```
