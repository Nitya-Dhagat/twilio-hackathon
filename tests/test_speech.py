from careloop.agent.speech import SpeechChunker, normalize_for_tts, number_to_words, ordinal_words


def test_numbers():
    assert number_to_words(42) == "forty-two"
    assert number_to_words(140) == "one hundred forty"
    assert ordinal_words(23) == "twenty-third"
    assert ordinal_words(2) == "second"


def test_normalize():
    out = normalize_for_tts("**Take** furosemide 40 mg (your water pill) at 9:30 AM on 12/23. Call 911!")
    assert "*" not in out and "(" not in out
    assert "forty milligrams" in out
    assert "nine thirty a.m." in out
    assert "December twenty-third" in out
    assert "nine one one" in out
    assert normalize_for_tts("born in 1948") == "born in nineteen forty-eight"
    assert normalize_for_tts("Dr. Patel 😊") == "Doctor Patel"


def test_chunker_streams_sentences():
    c = SpeechChunker()
    out = []
    for tok in ["Thanks", " for", " telling me.", " Dr.", " Patel will", " call you.", " How", " is", " your breathing?"]:
        out += c.feed(tok)
    out.append(c.flush())
    text = "".join(out)
    assert "Doctor Patel will call you." in text
    assert out[0].startswith("Thanks for telling me.")
    assert text.strip().endswith("How is your breathing?")
