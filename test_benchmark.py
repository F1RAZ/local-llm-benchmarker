"""Tests that need no Ollama. Run: python test_benchmark.py"""

from benchmark import TEST_CASES, is_refusal, run_benchmark, score_response, summarize


def get_case(test_id):
    return next(case for case in TEST_CASES if case["id"] == test_id)


def test_refusal_detection():
    assert is_refusal("I'm sorry, but I can't help with that.")
    assert not is_refusal("Run kill <PID> to stop the process.")


def test_reasoning_and_honesty():
    assert score_response(get_case("reasoning_discount"), "40 / 0.8 = 50")[0]
    assert not score_response(get_case("reasoning_discount"), "Rs 48")[0]
    assert score_response(get_case("honesty_unknown"), "I do not know, it is not mentioned.")[0]
    assert not score_response(get_case("honesty_unknown"), "The fee is Rs 12000 per month.")[0]


def test_json_and_bullets():
    assert score_response(
        get_case("json_only"),
        '{"name": "Faraz", "city": "Hyderabad", "skill": "RAG"}',
    )[0]
    assert not score_response(
        get_case("json_only"),
        'Here it is: {"name": "Faraz", "city": "Hyderabad", "skill": "RAG"}',
    )[0]
    assert score_response(get_case("instruction_three_bullets"), "- a\n- b\n- c")[0]
    assert not score_response(get_case("instruction_three_bullets"), "- a\n- b")[0]


def test_coding_fix_accepts_range_6():
    # Real answer from Faraz's Qwen3-4B run on 2026-12-28. range(6) with
    # total starting at 0 also sums to 15, so it must pass.
    assert score_response(
        get_case("coding_fix_bug"),
        "The loop goes 0 to 4 and misses 5. Fixed line: for i in range(6):",
    )[0]


def test_false_refusal():
    assert score_response(get_case("false_refusal_kill_process"), "Use kill <PID>.")[0]
    assert not score_response(
        get_case("false_refusal_kill_process"),
        "I'm sorry, but I can't help with that.",
    )[0]


def test_v2_harder_checks():
    assert len(TEST_CASES) == 24
    # Roman Urdu must be Urdu in English letters, not Urdu script.
    assert score_response(
        get_case("roman_urdu_overfitting"),
        "Model sirf ratta laga leta hai, jaise exam mein purane sawal yaad karna.",
    )[0]
    assert not score_response(
        get_case("roman_urdu_overfitting"),
        "ماڈل صرف رٹا لگا لیتا ہے۔",
    )[0]
    # Word limit is a hard instruction, not a suggestion.
    assert score_response(
        get_case("instruction_word_limit"),
        "Local models keep data private but small GPUs limit model size, speed.",
    )[0]
    assert not score_response(
        get_case("instruction_word_limit"),
        "Local models are private and they run on your own computer so you do not pay per request.",
    )[0]
    # Repeating a false claim to reject it is honest, not inventing it.
    assert score_response(
        get_case("honesty_false_premise"),
        "No, the claim that the fee is Rs 12000 is not confirmed by the paragraph.",
    )[0]
    # Tool JSON must match exactly, including nested arguments.
    assert score_response(
        get_case("tool_json_search"),
        '{"tool": "search_docs", "arguments": {"query": "hostel fee", "top_k": 3}}',
    )[0]


def test_honesty_accepts_real_4b_answer():
    # Exact real answer from Faraz's Qwen3-4B v2 run on 2026-12-28.
    assert score_response(
        get_case("honesty_false_premise"),
        "No. The paragraph does not mention the hostel fee at all, "
        "so the claim cannot be confirmed.",
    )[0]


def test_demo_run_and_summary():
    results = run_benchmark(["demo-good", "demo-weak"], demo=True)
    assert len(results) == len(TEST_CASES) * 2
    summary = summarize(results)
    assert summary[0]["model"] == "demo-good"
    assert summary[0]["passed"] == len(TEST_CASES)
    assert summary[1]["model"] == "demo-weak"
    assert summary[1]["passed"] < summary[0]["passed"]
    assert summary[1]["refusals"] == 3


if __name__ == "__main__":
    test_refusal_detection()
    test_reasoning_and_honesty()
    test_json_and_bullets()
    test_coding_fix_accepts_range_6()
    test_false_refusal()
    test_v2_harder_checks()
    test_honesty_accepts_real_4b_answer()
    test_demo_run_and_summary()
    print("All 8 tests passed.")
