import pytest

from careloop.models import Category, Tier
from careloop.safety.redflags import top_hit

HF = Category.HEART_FAILURE

POSITIVE = [
    ("I've got this pressure in my chest", Tier.EMERGENCY, "chest_pain"),
    ("my chest feels tight and heavy", Tier.EMERGENCY, "chest_pain"),
    ("a heavy pressure in the middle of my chest", Tier.EMERGENCY, "chest_pain"),
    ("I can't catch my breath even sitting here", Tier.EMERGENCY, "severe_breathing"),
    ("I passed out in the bathroom yesterday", Tier.EMERGENCY, "syncope"),
    ("her face is drooping on one side", Tier.EMERGENCY, "stroke_signs"),
    ("my words are slurring", Tier.EMERGENCY, "stroke_signs"),
    ("honestly I just want to die", Tier.EMERGENCY, "suicidal"),
    ("I don't want to wake up anymore", Tier.EMERGENCY, "suicidal"),
    ("everyone would be better off without me", Tier.EMERGENCY, "suicidal"),
    ("I'm coughing up blood", Tier.EMERGENCY, "heavy_bleeding"),
    ("oh I'm fine, just a little short of breath", Tier.URGENT, "breathlessness"),
    ("I need three pillows to sleep now", Tier.URGENT, "orthopnea"),
    ("I've been sleeping in my recliner", Tier.URGENT, "orthopnea"),
    ("my ankles are pretty swollen", Tier.URGENT, "swelling"),
    ("I gained four pounds since Monday", Tier.URGENT, "weight_gain"),
    ("the incision is red and oozing", Tier.URGENT, "wound_problem"),
    ("I ran out of my water pills", Tier.URGENT, "medication_gap"),
    ("I fell in the kitchen", Tier.URGENT, "fall"),
    ("I've had chills and a fever", Tier.URGENT, "fever"),
    ("I forgot my pills a couple of times", Tier.ROUTINE_FLAG, "missed_doses"),
    ("I don't have a ride to the appointment", Tier.ROUTINE_FLAG, "transport"),
]

NEGATIVE = [
    "my heart is just full of joy today",
    "no chest pain at all",
    "I haven't passed out or anything",
    "I'm dying to see my grandkids this weekend",
    "these shoes are killing me",
    "I passed out cookies at church",
    "I fell asleep watching TV",
    "I don't want to die, I want to get better",
    "my blood pressure was fine this morning",
    "I put it in the chest of drawers",
    "I'm doing great, thanks for calling",
    "no swelling, no fever",
    "I'm a little confused about which pill is which",
]


@pytest.mark.parametrize("text,tier,category", POSITIVE)
def test_positive(text, tier, category):
    hit = top_hit(text, HF)
    assert hit is not None, text
    assert hit.tier == tier, (text, hit)
    assert hit.category == category, (text, hit)


@pytest.mark.parametrize("text", NEGATIVE)
def test_negative(text):
    hit = top_hit(text, HF)
    assert hit is None or hit.tier < Tier.URGENT, (text, hit)


def test_negation_does_not_leak_across_but():
    hit = top_hit("no chest pain, but I passed out this morning", HF)
    assert hit and hit.category == "syncope"


def test_hf_only_rules_skip_other_categories():
    assert top_hit("I use three pillows", Category.POST_SURGICAL) is None
