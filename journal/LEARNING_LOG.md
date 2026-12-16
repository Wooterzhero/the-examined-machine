# Learning log

One entry per study session, newest first. This tracks the journey: time spent, what was done, and how.

**Mode** says how the work was done, so the record stays honest:
- **Video / reading:** watching or reading, with notes.
- **With Claude:** Claude explained, checked, or guided.
- **Solo:** done alone, start to finish.

## Totals

| Date | Time | Focus | Mode |
|---|---|---|---|
| 2026-12-13 | 1.5 h | Course Unit 1, lesson 1: booleans, comparisons, if/elif/else, functions | With Claude |
| 2026-12-07 | 3.5 h | Valence compass (notebook 0005): scored a sentence and 15 test words against love − hate; first lists, loops and functions | With Claude |
| 2026-11-28 | ~5 h | Video 1, first 15 minutes: neurons, layers, activation vectors. Then project setup: this log, GitHub prep, new name | Video + with Claude |

**Total so far:** ~10 h over 3 logged days. (A study session on 2026-12-02 is not logged yet.)

---

## 2026-12-13 (Sunday)

**Time:** 1.5 hours (course focus timer, plus some work away from the course).
**Mode:** with Claude. The lessons are study material Claude wrote for me. I ran and changed the cells, did the Try its, and asked the Ask panel (Claude) when stuck.
**Course:** The Examined Machine (`lab course`), Unit 1, lesson 1, "Booleans and conditionals".

**What I did**
- Worked through every card of the lesson 1 tutorial: True/False, the six comparisons, `and`/`or`/`not`, `if`/`else`, `elif`, functions, and the `if` inside every neuron (ReLU).
- Did the Try its. The `elif` one confused me: the code already worked, and the task was to break it on purpose (swap the questions, set size to 11). It prints "medium" instead of "large".
- Used the Ask panel for the first time (4 questions).
- Wrote a first "in my own words" answer about booleans and `if`.

**What I got wrong, and fixed**
- My first draft called a boolean a function. A boolean is a value, `True` or `False`. A comparison like `temp > 20` makes one, and `if` uses it to decide whether to run a block.

**Ideas covered**
- One `=` stores a value; `==` asks a question.
- Python reads `if` / `elif` from the top and stops at the first True, so ask the narrowest question first.
- `def` writes a function down; `return` hands the answer back. `print` only shows it.

**Course changes (made by Claude, from my feedback)**
- The Ask chat now only remembers what was said on the card I'm on. Before, it answered about the wrong card.
- Enter sends a question, Shift + Enter adds a new line.
- Every tutorial Try it has a "Check your answer" reveal.
- Six cards have an optional "Show the code as a diagram" panel: notes with lines into the code.

**Open questions**
- Would a short video at the start of each lesson help me more? I think watching someone explain and show it first would.

**Next**
- The lesson 1 exercise.
- The blank-page task, when I get to it.

---

## 2026-12-07 (Monday)

**Time:** 3.5 hours, 6:00 to 9:30 pm.
**Mode:** with Claude. I typed every cell and made the predictions. Claude wrote the code for each step and explained it line by line.
**Notebook:** [notebooks/0005.ipynb](../notebooks/0005.ipynb). **Explainer:** [docs/notebook_0005_guide.html](../docs/notebook_0005_guide.html), an annotated diagram of every cell, built by Claude as I went.

**What I did**
- Read a summary of Anthropic's interpretability priorities update (Dec 3, 2026). Main takeaway: the team now studies the model's own neurons and attention heads more than sparse autoencoders.
- Learned what a sparse autoencoder does (spreads 768 numbers into many "clean idea" slots).
- Restarted the lab and reran notebook 0005 from the top: load GPT-2, build the love − hate direction at block 6, shrink it to length 1 (`unit`).
- Typed five new cells:
  1. The test sentence's arrows at block 6. I guessed the shape [9, 768] before running.
  2. One score per token: `sent_vecs @ unit`. I guessed the shape [9].
  3. Picked 15 test words (5 positive, 5 negative, 5 neutral) and checked each is a single token. " adoration" split, so I swapped in " admiration".
  4. Scored each word on its own.
  5. Averaged each group, using my first two functions (`score`, `average`).
- Read a summary of Berg & Kaiser, "Language Models Act on Hidden Valence" (2026): a bigger version of this same idea, which tested whether models act on a valence direction.

**Results**
- Sentence " I adore my dog but I despise rain": " adore" +9.06 (highest), " despise" -12.69 (lowest). My prediction was right. The two " I"s scored differently (-3.17 vs -0.48), so context changes the reading. " rain" was -9.92: either rain is gloomy, or " despise" leaks into it.
- 15 words: averages of positive +2.06, neutral -4.97, negative -12.03. The order held as I predicted.
- All 5 negatives landed below every neutral word. The positives overlapped the neutrals: " bliss" -3.54 and " admiration" -1.74.
- The compass's zero isn't the middle: neutral words sit around -5.

**Ideas covered**
- A tensor is PyTorch's container for numbers, and its shape counts them in each direction.
- A dot product with a unit vector is a score: how far an arrow reaches along that direction.
- `[0, -1]` picks the last token; `[0]` keeps every token.
- Lists, `for` loops, `+` to join lists, `def` / `return`, a running total, `len`.
- One sentence can look perfect; testing more words shows what really holds.

**In my own words** (three sentences, written by me)
1.
2.
3.

**Open questions**
- Why is the positive end weaker than the negative end?
- Is " rain" negative by itself? Test " I love rain".
- Could the compass be checked against human ratings for thousands of words? (Needs a download, so it needs approval first.)

**Next**
- Continue with the new study course built tonight in another session.
- Possible experiment: score many more words against human valence ratings.
- A blank-page task: writing code from an empty cell, without hints.

---

## 2026-11-28 (Saturday)

**Time:** about 5 hours across the day (my own estimate, probably a bit more). About 3.5 hours of that was the evening session with Claude, roughly 9:35 pm to 1:05 am.
**Mode:** video + questions with Claude. No code typed.
**Notes:** [notes/video1_science_of_neural_networks.md](notes/video1_science_of_neural_networks.md), typed up from my handwritten pages 1 and 2.

**What I did**
- Found the "Neural Breakdown with AVB" mech-interp series and its companion repo and book.
- Watched the first 15 minutes of video 1, "The Science of Neural Networks (Intro to Mechanistic Interpretability)". Took notes by hand.
- Asked Claude to define the words I got stuck on: layer, activation strength, activation vector.
- Linked them to 3Blue1Brown ideas: linear transformation ("movement of space"), linear combination (a sum of scaled arrows), determinant (area, parked for later).
- Played with an interactive cat/car demo: two neurons, two concept directions, one activation vector.
- Claude read the companion repo online and checked it against this lab. Nothing was downloaded.

**Project setup (with Claude)**
- Started this learning log and the typed notes folder.
- Renamed the project to The Examined Machine (working title) and added an Inspirations section to the README.
- Claude ran a privacy check on every commit before going public. It came back clean.
- Rewrote the README intro for outside readers, with an honest note about Claude's help.
- Pushed to GitHub myself for the first time in a while, after finding the key's passphrase. The repo is still private.

**Ideas covered**
- A neuron is one number. A layer is a column of neurons.
- Activation strength is how big a neuron's number is. There is no fixed maximum.
- One neuron's maths: dot product with its weights, plus bias, then ReLU.
- A single neuron often fires for unrelated things (polysemantic).
- The activation vector is the whole layer's numbers as one arrow. Concepts are directions.

**In my own words** (three sentences, written by me)
1.
2.
3.

**Open questions**
-

**Next**
- Continue video 1 from 15:02, section 02 "Antipodal pairs" (superposition: fitting two concepts into one number).
- Then book chapters 1 and 3 at mechinterp.neuralavb.com.
- First code: type experiment 01, "two concepts, one number", in a notebook.
