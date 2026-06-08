import numpy as np
from typing import List
from preprocessing import read_test, represent_input_with_features, Feature2id
from tqdm import tqdm

START = "*"
BEAM_SIZE = 200


def _get_word_to_candidate_tags(feature2id: Feature2id):
    word_to_seen_tags = getattr(feature2id.feature_statistics, "word_to_seen_tags", None)
    if word_to_seen_tags:
        return word_to_seen_tags
    return {}


def memm_viterbi(
    sentence: List[str],
    pre_trained_weights: np.ndarray,
    feature2id: Feature2id,
    restrict_seen_tags: bool = True,
) -> List[str]:
    """
    Runs MEMM Viterbi over a single sentence and returns predicted tags.

    @param sentence: a padded word list of the form ["*", "*", w1, w2, ..., wN, "~"],
                     as produced by read_test. Indices 0-1 are start padding, index -1 is end padding.
    @param pre_trained_weights: the weight vector w of shape (n_features,)
    @param feature2id: the Feature2id object (provides feature_to_idx, feature_statistics.tags, etc.)
    @param restrict_seen_tags: when True, seen words are decoded only with tags observed for them in training.
    @return: a list of N predicted tags, one for each real word in the sentence.

    You may implement Beam Search to improve runtime.
    Use represent_input_with_features to compute active feature indices for a history,
    and compute q(tag | history) as softmax over dot products with pre_trained_weights.
    """
    tag_counts = feature2id.feature_statistics.tags_counts
    # Candidate real-word tags. Padding/stop tags should never be emitted for a word.
    possible_tags = sorted(
        (tag for tag in feature2id.feature_statistics.tags if tag not in {START, "~"}),
        key=lambda tag: (-tag_counts[tag], tag),
    )
    word_to_seen_tags = _get_word_to_candidate_tags(feature2id)
    if not possible_tags:
        return []

    first_word_idx = 2
    last_word_idx = len(sentence) - 2
    if last_word_idx < first_word_idx:
        return []

    # Before tagging word k, a DP state is the two previous tags: (y_{k-2}, y_{k-1}).
    # Its value is the best log-probability of any tag sequence ending with that pair.
    scores = {(START, START): 0.0}
    # backpointers[(k, (y_{k-1}, y_k))] stores the best y_{k-2}.
    backpointers = {}

    for k in range(first_word_idx, last_word_idx + 1):
        next_scores = {}
        if restrict_seen_tags:
            candidate_tags = word_to_seen_tags.get(sentence[k], possible_tags)
        else:
            candidate_tags = possible_tags
        current_word_tags = sorted(candidate_tags, key=lambda tag: (-tag_counts[tag], tag))
        for (pp_tag, p_tag), prev_score in scores.items():
            # Compute the MEMM normalization over the full real tagset.
            # Restriction only prunes outgoing candidates; it must not change q(tag | history).
            tag_scores = []
            for c_tag in possible_tags:
                history = (sentence[k], c_tag, sentence[k - 1], p_tag, sentence[k - 2], pp_tag, sentence[k + 1])
                feature_ids = represent_input_with_features(history, feature2id.feature_to_idx)
                tag_scores.append(pre_trained_weights[feature_ids].sum() if len(feature_ids) > 0 else 0.0)

            # Stable log-softmax: log q(c_tag | history) = score(c_tag) - logsumexp(scores).
            tag_scores = np.array(tag_scores)
            max_score = tag_scores.max()
            log_denominator = max_score + np.log(np.exp(tag_scores - max_score).sum())
            log_probs = tag_scores - log_denominator
            tag_to_log_prob = dict(zip(possible_tags, log_probs))

            for c_tag in current_word_tags:
                # Move the second-order state window forward: (pp, p) -> (p, current).
                state = (p_tag, c_tag)
                candidate_score = prev_score + tag_to_log_prob[c_tag]
                if state not in next_scores or candidate_score > next_scores[state]:
                    next_scores[state] = candidate_score
                    backpointers[(k, state)] = pp_tag
        # Beam pruning keeps decoding fast while retaining the strongest partial paths.
        if len(next_scores) > BEAM_SIZE:
            next_scores = dict(sorted(next_scores.items(), key=lambda item: item[1], reverse=True)[:BEAM_SIZE])
        scores = next_scores

    # Pick the best final pair (y_{N-1}, y_N), then recover earlier tags via backpointers.
    best_state = max(scores, key=scores.get)
    predicted_tags = [None] * (last_word_idx - first_word_idx + 1)
    predicted_tags[-1] = best_state[1]
    if len(predicted_tags) > 1:
        predicted_tags[-2] = best_state[0]

    state = best_state
    for k in range(last_word_idx, first_word_idx + 1, -1):
        pp_tag = backpointers[(k, state)]
        # k maps from sentence indices with two leading paddings into predicted_tags indices.
        predicted_tags[k - first_word_idx - 2] = pp_tag
        state = (pp_tag, state[0])

    return predicted_tags


def tag_all_test(
    test_path: str,
    pre_trained_weights: np.ndarray,
    feature2id: Feature2id,
    predictions_path: str,
    tagged: bool = False,
    restrict_seen_tags: bool = True,
) -> None:
    """
    Tags all sentences in test_path using memm_viterbi and writes results to predictions_path.
    @param tagged: set to True if test_path is a .wtag file (word_TAG format), False for plain .words files
    """
    test = read_test(test_path, tagged=tagged)

    output_file = open(predictions_path, "w")

    for sen in tqdm(test, total=len(test)):
        sentence = sen[0]
        pred = memm_viterbi(sentence, pre_trained_weights, feature2id, restrict_seen_tags=restrict_seen_tags)
        sentence = sentence[2:-1]
        for i in range(len(pred)):
            if i > 0:
                output_file.write(" ")
            output_file.write(f"{sentence[i]}_{pred[i]}")
        output_file.write("\n")
    output_file.close()
