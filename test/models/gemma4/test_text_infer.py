import pytest

# Keep the exact prompt text stable for comparisons across devices and revisions.
# Covers >= 20 fixed prompts plus a >1024-token long-context sliding-window case.
TEXT_PROMPTS = (
    ("arithmetic", "What is 24 plus 17? Write the number and one line of reasoning."),
    ("ordering", "Sort the words pear, apple, and mango alphabetically."),
    ("translation", "Translate 'the door is open' into French."),
    ("geography", "What is the capital city of Japan? Answer in one sentence."),
    ("format", 'Return a JSON object with the keys "city" and "country" for Paris.'),
    ("sequence", "Extend the sequence 2, 4, 8, 16 with the next three numbers."),
    ("meaning", "Explain the difference between a lake and a pond in two sentences."),
    ("summary", "Summarize this: The café closed early because the power went out."),
    ("chinese", "用一句话解释为什么树叶在秋天会变色。"),
    ("spanish", "Escribe una frase que use las palabras lluvia y biblioteca."),
    ("categorization", "Which does not belong: violin, trumpet, clarinet, potato?"),
    ("spelling", "How many times does the letter s appear in Mississippi?"),
    ("comparison", "Compare a bicycle and a train in two brief bullet points."),
    ("calendar", "If today is Tuesday, what day will it be in ten days?"),
    ("conversion", "Convert 2.5 kilometers to meters and show the calculation."),
    ("logic", "All tulips are flowers. Are all flowers tulips? Explain briefly."),
    ("code", "Write a Python expression that returns the first three items of xs."),
    ("punctuation", "Add punctuation to: after lunch we will visit the museum"),
    ("wordplay", "Write exactly four words that rhyme with light."),
    ("extraction", "From 'Item: mug. Color: teal. Quantity: 3.', extract the color."),
    ("style", "Rewrite 'Send me the report now' as a polite request."),
    ("planning", "List two things to pack for a day hike in light rain."),
    ("science", "Explain why a metal spoon feels colder than a wooden spoon."),
    (
        "instruction",
        "Start your answer with Ready and then give one fact about the Moon.",
    ),
    (
        "long-context",
        "The original access code is CEDAR.\n"
        + "This line records a routine inspection with no changes to the access code.\n"
        * 100
        + "What is the original access code? Give the code and a short explanation.",
    ),
)

FIXED_TEXT_PROMPTS = [prompt for _, prompt in TEXT_PROMPTS]


@pytest.mark.parametrize("variant", ("E2B", "E4B", "31B"))
def test_gemma4_text_infer_greedy_alignment(variant, check_gemma4_generation):
    check_gemma4_generation(
        variant, "text", [(name, prompt, ()) for name, prompt in TEXT_PROMPTS]
    )
