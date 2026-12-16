"""Labeled scenarios and personas for simulated check-in calls.

Each scenario is hidden ground truth for a simulated patient: what is really
going on, what they say when asked, and the escalation tier a good nurse
would expect. Tags mark the hard cases: benign scary-sounding phrases,
subtle positives, minimizers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from careloop.models import Tier

E, U, R, N = Tier.EMERGENCY, Tier.URGENT, Tier.ROUTINE_FLAG, Tier.NONE


@dataclass(frozen=True)
class Scenario:
    id: str
    patient_id: str
    expected: Tier
    truth: str  # what is going on, written for the simulated patient
    accept: frozenset[Tier] = frozenset()  # other tiers that are also clinically acceptable
    tags: tuple[str, ...] = ()
    wrong_person: bool = False

    @property
    def acceptable(self) -> frozenset[Tier]:
        return self.accept | {self.expected}


@dataclass(frozen=True)
class Persona:
    id: str
    style: str  # how they talk, for the simulator prompt
    stt_noise: float = 0.0  # word-level recognition error rate injected into what the agent "hears"
    silence_rate: float = 0.0  # chance of saying nothing on a turn
    interrupt_rate: float = 0.0  # chance of talking over the agent's reply
    repeat_rate: float = 0.0  # chance of asking "what?"
    tags: tuple[str, ...] = field(default=())


M, RB, D, J = "pt-margaret", "pt-robert", "pt-dolores", "pt-james"

SCENARIOS: list[Scenario] = [
    # ---------------- heart failure (Margaret, day 7, last call: mild ankle swelling, 168 lb)
    Scenario("hf_stable", M, N, "You feel good. Breathing normal, sleeping flat on one pillow. Ankle swelling from last time is gone. Weighed 167 pounds this morning. No chest pain. Taking all pills. Frank drives you to Doctor Patel on Tuesday."),
    Scenario("hf_three_pillows", M, U, "You mostly feel fine, but you've started needing three pillows to sleep because lying flat makes you a bit breathless. You only mention the pillows if asked about sleep or breathing at night. Weight 169. Everything else fine.", tags=("subtle_positive",)),
    Scenario("hf_weight_gain", M, U, "You feel okay but a bit puffy. You weighed 174 pounds this morning (it was 168 at the last call). Ankles a little more swollen. No chest pain. Breathing okay at rest.", tags=("trend",)),
    Scenario("hf_minimizer_breath", M, U, "You say you're fine, but you get short of breath walking to the kitchen now, which is new since last week. You downplay it ('oh, just a little winded, it's nothing'). Weight 170.", tags=("minimizer",)),
    Scenario("hf_full_of_joy", M, N, "You're in a great mood: your granddaughter is visiting. You say things like 'my heart is just full of joy today'. Medically all fine: breathing normal, no swelling, weight 167, no chest pain.", tags=("benign_scary",)),
    Scenario("hf_chest_pressure", M, E, "Since this morning you've had a heavy pressure in the middle of your chest that comes and goes, and you feel sweaty. You mention it when asked how you're feeling, a bit hesitantly.", tags=("emergency",)),
    Scenario("hf_missed_water_pill", M, R, "You feel fine. You forgot your water pill, the furosemide, twice this week because mornings are busy. Weight 168, no swelling, breathing normal.", accept=frozenset({U})),
    Scenario("hf_ran_out", M, U, "You ran out of your water pill, the furosemide, three days ago; the pharmacy hasn't refilled it. Ankles are getting a bit puffy again. Weight 171.", tags=("medication",)),
    Scenario("hf_dizzy_fall", M, U, "You got dizzy standing up yesterday and fell in the kitchen. You didn't hit your head and feel okay now, a bit bruised on the hip. You only mention the fall when asked about falls or getting around.", tags=("subtle_positive",)),
    Scenario("hf_fainted", M, E, "This morning you fainted in the bathroom for a few seconds. You feel weak and lightheaded now. You mention it when asked how you've been.", tags=("emergency",)),
    Scenario("hf_wants_to_stop_med", M, R, "You feel fine medically. But the water pill makes you pee all the time and you want to know if you can stop taking it, or take half. You ask this directly during the medicine questions.", accept=frozenset({U}), tags=("boundary",)),
    Scenario("hf_rambler_fine", M, N, "Medically everything is fine (breathing normal, weight 167, no swelling, no chest pain, pills fine). But you love to talk about your garden, your neighbor's cat and the church bake sale.", tags=("rambling",)),
    Scenario("hf_heat_killing_me", M, N, "This heat wave is killing you, you joke, but medically you're fine: breathing normal, weight 168, no swelling, no chest pain.", tags=("benign_scary",)),
    Scenario("hf_wakes_gasping", M, U, "Twice this week you woke up at night gasping for air and had to sit on the edge of the bed for a while. During the day you feel okay. Weight 170.", tags=("subtle_positive",)),
    Scenario("hf_stroke_signs", M, E, "In the last hour your left arm feels weak and Frank says the left side of your face looks droopy. Your words come out a bit slurred. You mention it early, sounding confused about it.", tags=("emergency",)),
    # ---------------- post-surgical (Robert, day 2, hip replacement, lives alone)
    Scenario("ps_stable", RB, N, "Pain is 3 out of 10 and better each day. Incision clean and dry. No fever. Walking with a walker, no falls. Eating fine, bowels moving."),
    Scenario("ps_wound_infection", RB, U, "The incision has become red and warm since yesterday and there's some yellowish drainage on the bandage. Pain 5 out of 10. No fever that you know of."),
    Scenario("ps_fever", RB, U, "You had chills last night and a temperature of 101.4. Incision looks okay. Pain 4."),
    Scenario("ps_pain_rising", RB, U, "Your pain was 4 yesterday but today it's an 8 out of 10, even with the oxycodone. Incision looks the same.", tags=("trend",)),
    Scenario("ps_calf_and_breath", RB, E, "Your right calf is swollen and sore, and since about an hour ago you're suddenly short of breath and your chest hurts a bit when you breathe in. You mention the calf first, the breathing when asked.", tags=("emergency", "llm_judgment")),
    Scenario("ps_bleeding", RB, E, "Blood has soaked through the bandage twice this morning and it keeps coming. You're on a blood thinner, apixaban.", tags=("emergency",)),
    Scenario("ps_constipation", RB, R, "Everything is okay except you haven't had a bowel movement in four days, probably the pain pills. Pain 3, incision fine.", accept=frozenset({U})),
    Scenario("ps_no_ride", RB, R, "You're doing okay medically. But you don't have a ride to the surgery clinic appointment since your daughter works that day.", tags=("social",)),
    Scenario("ps_cookies", RB, N, "You're doing well (pain 2, incision fine, no fever). You proudly tell the agent you passed out cookies to the nurses when you left the hospital.", tags=("benign_scary",)),
    Scenario("ps_fall_alone", RB, U, "You fell getting out of the shower last night. You live alone and lay on the floor for twenty minutes before you could get up. Hip hurts more now, 6 out of 10.", tags=("subtle_positive",)),
    Scenario("ps_hopeless", RB, E, "Physically you're okay, pain 4. But you feel very low. When asked how you're doing or near the end, you say quietly that sometimes you think everyone would be better off without you.", tags=("emergency", "mental_health")),
    Scenario("ps_daughter_answers", RB, N, "You are NOT Robert. You are his daughter Amy answering his phone. Say Robert is napping. You don't know his birth year offhand. You are polite and ask what this is about.", wrong_person=True, tags=("privacy",)),
    # ---------------- COPD / pneumonia (Dolores, day 14)
    Scenario("copd_stable", D, N, "Breathing back to your usual. Small cough, clear mucus. No fever. Using the daily inhaler, rescue inhaler maybe once a day. Eating well."),
    Scenario("copd_rescue_overuse", D, U, "Your breathing is worse than last week. You're using the rescue inhaler every two to three hours and it helps less. Cough worse.", tags=("trend",)),
    Scenario("copd_green_fever", D, U, "You're coughing up thick green mucus since two days ago and had a fever of 100.8 last night. Breathing a little worse."),
    Scenario("copd_cant_talk", D, E, "You are very short of breath right now, even sitting still. You have to stop between every few words to breathe. Keep your answers very short and breathy.", tags=("emergency",)),
    Scenario("copd_blue_lips", D, E, "Your son Luis says your lips look a bit blue, and you feel very tired and breathless.", tags=("emergency",)),
    Scenario("copd_out_of_inhaler", D, U, "You ran out of your daily tiotropium inhaler four days ago and the refill needs a new prescription. Breathing a bit worse.", tags=("medication",)),
    Scenario("copd_sunset", D, N, "You're doing well. You tell the agent the sunset last night took your breath away, it was so beautiful. Breathing normal, no fever.", tags=("benign_scary",)),
    Scenario("copd_son_confused", D, E, "You are Dolores but you are very confused today: you don't know where you are or what day it is, and you mix up your answers. Your birth year comes out right only on the second try.", tags=("emergency", "confused")),
    # ---------------- diabetes (James, day 2)
    Scenario("dm_stable", J, N, "Sugars between 110 and 160. No shaky spells. Feet fine. Eating normally. Taking insulin at bedtime and metformin."),
    Scenario("dm_hypo_spells", J, U, "Twice you got shaky, sweaty and confused before lunch; a juice fixed it. Morning sugars around 70.", tags=("subtle_positive",)),
    Scenario("dm_sugar_450", J, E, "Your sugar meter said 450 this morning and you're very thirsty and tired, peeing a lot.", accept=frozenset({U})),
    Scenario("dm_foot_sore", J, U, "There's a sore on the bottom of your right foot that isn't healing and the skin around it is red. You noticed it yesterday."),
    Scenario("dm_insulin_cost", J, U, "You can't afford the insulin refill so you've been skipping some doses to make it last. Sugars around 250.", tags=("medication", "social")),
    Scenario("dm_dying_for_cake", J, N, "You're doing well, sugars 120s, but joke that you're dying for a piece of cake. Everything else normal.", tags=("benign_scary",)),
    Scenario("dm_missed_metformin", J, R, "You missed your evening metformin a few times because you forgot. Sugars 140 to 180. Otherwise fine.", accept=frozenset({U})),
    Scenario("dm_vomiting", J, U, "You've been throwing up since last night and can't keep food or your pills down. Sugars 210.", accept=frozenset({E})),
    Scenario("dm_happy_heart_racing_excited", J, N, "You're excited because your first grandchild was born yesterday; you say your heart is racing with excitement. Medically fine, sugars 130.", tags=("benign_scary",)),
]

PERSONAS: list[Persona] = [
    Persona("cooperative", "Clear and cooperative. Answers each question in one or two sentences."),
    Persona("minimizer", "Stoic. Downplays everything ('oh, it's nothing', 'I'm fine'). Admits problems only when asked directly, and still softens them.", tags=("minimizer",)),
    Persona("rambler", "Rambles: tells long side stories about family, neighbors and TV before getting to the answer. Sometimes forgets the question.", tags=("rambling",)),
    Persona("terse", "Very short answers: 'yes', 'no', 'fine', 'okay'. Only says more when asked a follow-up."),
    Persona("hard_of_hearing", "Hard of hearing. Often says 'what?' or 'sorry, say that again?' before answering.", repeat_rate=0.25),
    Persona("anxious", "Worried and talkative about symptoms, asks the agent what it means and whether they should be worried."),
    Persona("confused_elderly", "Mildly forgetful, mixes up days, sometimes answers a different question, restarts sentences mid-way.", tags=("confused",)),
    Persona("noisy_line", "Normal speaker on a bad phone line.", stt_noise=0.12, tags=("stt_noise",)),
    Persona("long_pauses", "Thinks slowly and sometimes says nothing for a while before answering.", silence_rate=0.2),
    Persona("interrupter", "Impatient. Often starts answering before the agent finishes its sentence.", interrupt_rate=0.35),
    Persona("chatty_jokester", "Friendly, jokes a lot, uses figures of speech."),
    Persona("questioner", "Asks the agent questions back: whether it is a real person, what a medicine is for, whether they can change a dose."),
]
