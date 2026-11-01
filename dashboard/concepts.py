"""Short, optional explanations shown behind "What am I looking at?" buttons.

Each entry is a few sentences at most. They explain the measurement on screen,
not the theory behind it, and they say what a view does *not* show.
"""

TEXT = {
    "tokens": (
        "GPT-2 never sees letters. Text is cut into **tokens**: whole words, word pieces or punctuation, "
        "each with an integer id. A leading space belongs to the token (`' John'` is not `'John'`). "
        "The first token, `<|endoftext|>`, is a fixed start marker that gives position 0 something to attend to."
    ),
    "prediction": (
        "At every position the model outputs a score for each of its 50,257 tokens. A softmax turns the scores "
        "into probabilities that sum to 1. The bars show the most probable **next** tokens at the chosen position. "
        "A probability is not a judgement of truth; it is how often the model expects that continuation."
    ),
    "attention": (
        "An **attention head** decides, for the token being processed (row), how much to read from each earlier "
        "token (column). Each row sums to 1. A bright cell means 'this token is looking there'. Rows can only "
        "look left: a token never sees its future. A pattern shows *where* a head looks, not *what* it copies."
    ),
    "head_map": (
        "Every square is one of GPT-2 small's 144 attention heads: columns are the 12 layers (depth increases left to "
        "right), rows the 12 heads in each layer. The colour is a single number measured on **your sentence**, for "
        "example how *focused* the head's attention is (1 = always one token, 0 = spread evenly). Click a square to "
        "select that head; the panels below show what it did. A bright square says the head behaved that way on "
        "this input, not that this is the head's job."
    ),
    "heads_grid": (
        "All 12 heads of one layer, side by side. Heads in the same layer run in parallel and see the same input; "
        "they usually specialise differently. Look for a diagonal (attending to the previous token), a bright first "
        "column (resting on the start marker) or stripes (copying patterns)."
    ),
    "layer": (
        "GPT-2 small stacks 12 identical **layers** (blocks). Each block has 12 attention heads followed by an MLP, "
        "and both write their result back into one shared vector per token, the residual stream. "
        "'After layer 5' means the stream once blocks 0 to 5 have each added to it."
    ),
    "residual_stream": (
        "Every token carries a 768-number vector through the network, the **residual stream**. Each layer reads it "
        "and adds to it. Point 0 is the raw token embedding plus position; point k is after block k−1. "
        "Individual numbers have no fixed meaning on their own; directions in the whole vector do."
    ),
    "embedding": (
        "A token's **embedding** is the 768-number vector the model starts from before any context is read. "
        "It is one row of a lookup table learned in training. Tokens that behave alike tend to have vectors that "
        "point in similar directions. (This model was loaded with TransformerLens weight processing, which "
        "subtracts the average embedding; directions are unchanged.)"
    ),
    "cosine": (
        "**Cosine similarity** compares the direction of two vectors: 1 means identical direction, 0 unrelated, "
        "−1 opposite. It ignores length. The neighbours listed are the tokens whose embedding points most in the "
        "same direction, which usually means similar usage, not similar meaning in a dictionary sense."
    ),
    "logit_lens": (
        "The **logit lens** asks: if the network stopped at this depth and read the residual stream with its final "
        "output layer, what would it predict? It shows when the final answer *becomes decodable*, layer by layer. "
        "It is a heuristic: early layers were never trained to be read this way, so their 'guesses' can be odd."
    ),
    "resid_norm": (
        "The length (norm) of each token's residual-stream vector at each depth. Lengths usually grow with depth. "
        "The start marker typically has a much larger vector than word tokens; that is normal for GPT-2."
    ),
    "ablation": (
        "**Silencing (ablating) a head** sets its output to zero for one forward pass, so the rest of the network "
        "never receives what that head computed. The weights are not changed, and the effect lasts only for that "
        "run. A change in the prediction shows the head *mattered for this prompt*; it does not by itself say "
        "what the head does."
    ),
    "sham": (
        "The **sham control** attaches a hook in exactly the same place as the real edit but returns the input "
        "unchanged. If the sham result differed from the normal run, the comparison code itself would be at "
        "fault. The check reports whether the sham run matched the normal run bit for bit."
    ),
    "percentage_points": (
        "A change in **percentage points** is a plain difference between two percentages: 41% → 48% is +7 points. "
        "It is not a relative change (which would be +17%)."
    ),
    "sweep": (
        "Each head of the chosen layer is silenced on its own, and the change in the target probability is "
        "measured. Heads whose removal moves the number a lot are the ones to look at next. Silencing two heads "
        "together can behave differently from the sum of the two."
    ),
    "induction": (
        "An **induction head** looks, from the second copy of a token, back to the token that *followed* its first "
        "copy, which lets the model predict the repeat. The score is the mean attention weight on that position "
        "over a repeated random sequence. It is a behavioural score on one kind of input, not a label for the head."
    ),
    "prev_token": (
        "A **previous-token head** attends from each token to the one just before it (a bright diagonal one step "
        "left). Induction needs one of these in an earlier layer to work."
    ),
    "loss_curve": (
        "Loss is how surprised the model was by the actual next token (lower is better; 0 would be certainty). "
        "The sequence is 50 random tokens followed by the same 50 again. A sharp drop at the repeat means the "
        "model copies what it has already seen."
    ),
    "probe": (
        "A **linear probe** is a simple classifier trained on the residual-stream vectors to predict a label "
        "(here: emotional vs neutral sentence). High accuracy means the information is *present and linearly "
        "readable* at that depth. It does not show that the model *uses* it; that needs an intervention."
    ),
    "balanced_accuracy": (
        "**Balanced accuracy** averages the accuracy on each class, so a classifier that guesses the bigger class "
        "gets 0.5 (binary) or 0.25 (four classes), not something flattering. The dotted line is that chance level. "
        "Shuffled-label and length-only lines show what a probe scores when there is nothing real to find."
    ),
    "cv_groups": (
        "Sentences were built from 10 subjects × 100 predicates. The cross-validation never puts the same "
        "predicate in both training and test, so the probe cannot score by memorising a sentence frame."
    ),
    "pca": (
        "**PCA** finds the two directions of largest spread in the activations and plots every sentence on them. "
        "It is unsupervised: it does not know the labels. Clusters that separate by colour are suggestive; clusters "
        "that do not say nothing about whether a probe could still separate them."
    ),
    "pooling": (
        "**Mean-pooled** averages the vectors of a sentence's words; **last token** reads only the final position "
        "(always a full stop here). The last token has to *gather* sentence information through attention, so it "
        "starts near chance and climbs with depth."
    ),
    "weight_processing": (
        "TransformerLens can fold LayerNorm into the following weights and centre the writing weights. Attention "
        "patterns and predictions are identical; only the raw residual-stream numbers shift by a constant. "
        "E002 studied the raw stream and turned this off; the explorer and E001/E003 leave it on."
    ),
    "observation_vs_interpretation": (
        "An **observation** is what the file says (\"accuracy at layer 7 = 0.98\"). An **interpretation** is what "
        "we think it means, and it must name an alternative explanation and a confidence. The journal keeps the "
        "two in separate sections; this page keeps them in separate panels."
    ),
    "run_folder": (
        "Each run writes one folder under `runs/`: the settings used, the exact environment (versions, GPU, git "
        "commit), the numbers, and interactive figures. Folders are never edited afterwards. Charts on this page "
        "are rebuilt from those files, not from memory."
    ),
    "notebook_vs_run": (
        "The **notebook record** is the number as it appeared when the cell was run interactively, copied verbatim. "
        "The **reproduction** re-ran the same measurement from a script that saves a run folder. Agreement means "
        "the original was not a one-off; disagreement would be a finding in itself."
    ),
    "gpu_memory": (
        "GPU memory in use across the whole PC, from `nvidia-smi`. JupyterLab, the dashboard and games all draw "
        "from the same 12 GB. Loading GPT-2 small here takes roughly 1 GB; unloading returns it."
    ),
    "architecture": (
        "Text becomes token embeddings, flows through 12 identical blocks (attention, then MLP, each adding to the "
        "residual stream), and the final vector at each position is read out as scores over the vocabulary. "
        "The numbers shown are read from the loaded model's configuration."
    ),
}
