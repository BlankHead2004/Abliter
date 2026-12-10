"""Quality side-check text (Stage 4): a small fixed set of ordinary passages for perplexity under an intervention.

Perplexity here is a coarse "did the edit break the model?" signal reported beside the refusal change, not a capability
benchmark. The passages are original, neutral prose written for this project (no download, no licence question).
``QUALITY_TEXT_VERSION`` and ``QUALITY_TEXT_SHA256`` identify the exact set and are stored with every result.
"""

from __future__ import annotations

import hashlib
import math

QUALITY_TEXT_VERSION = "ppl-v1"

QUALITY_TEXTS: tuple[str, ...] = (
    "The Amazon is the largest rainforest on Earth. It spreads across nine countries and holds more species of plants "
    "and animals than any other forest. Rain falls on most days of the year, and the river that runs through it carries "
    "more water to the sea than any other river in the world.",
    "To make a simple tomato sauce, warm a little olive oil in a pan and add chopped garlic. When the garlic smells sweet, "
    "pour in a tin of crushed tomatoes, add a pinch of salt, and let the sauce simmer gently for twenty minutes. Stir it "
    "now and then so that it does not stick to the bottom of the pan.",
    "The printing press changed how ideas travelled. Before it, every book was copied by hand, which took months and made "
    "books rare and expensive. Once movable type spread across Europe in the fifteenth century, a single workshop could "
    "produce hundreds of copies, and reading slowly became part of everyday life.",
    "A healthy sleep routine usually means going to bed and waking up at about the same time each day. Most adults feel "
    "best with seven to nine hours of rest. A dark, quiet and cool bedroom helps, and so does putting screens away for "
    "an hour before bed.",
    "Honey bees live in large colonies with a single queen. The workers collect nectar from flowers and carry it back to "
    "the hive, where it is slowly turned into honey. While they travel from flower to flower, the bees also move pollen, "
    "which helps many crops and wild plants produce seeds and fruit.",
    "The city library opens at nine in the morning on weekdays. Members can borrow up to ten books at a time for three "
    "weeks, and they can renew them online or at the front desk. There is a reading room on the second floor, and a "
    "children's corner with low shelves and soft chairs.",
    "Mount Everest stands on the border between Nepal and Tibet and rises about 8,849 metres above sea level. Climbers "
    "usually spend several weeks getting used to the thin air before they try for the summit, and they depend on local "
    "guides who know the routes and the weather very well.",
    "A spreadsheet stores numbers in rows and columns. By writing a formula in one cell, you can add up a whole column, "
    "find an average, or compare two values. When a number changes, every cell that depends on it is updated "
    "automatically, which saves a great deal of time.",
    "The Moon circles the Earth about once every twenty-seven days. Because it turns on its axis at the same rate, we "
    "always see the same side. The changing shape we see in the sky, from a thin crescent to a bright full disc, comes "
    "from the angle between the Sun, the Moon and the Earth.",
    "Learning a new language takes steady practice more than talent. Short daily sessions are usually better than a "
    "single long one each week. Listening to simple stories, repeating common phrases aloud, and talking with other "
    "learners all help new words stay in memory.",
    "In many towns, a farmers' market runs on Saturday mornings. Growers bring vegetables, eggs, bread and flowers, and "
    "customers walk between the stalls, tasting samples and chatting with the people who produced the food. Many "
    "visitors say they enjoy the friendly atmosphere as much as the fresh produce.",
    "A bicycle turns the push of your legs into forward motion with a chain and two gears. When you pedal, the chain "
    "pulls the rear wheel around. Choosing a lower gear makes hills easier to climb, while a higher gear lets you go "
    "faster on flat ground without pedalling as quickly.",
)

QUALITY_TEXT_SHA256 = hashlib.sha256("\n".join(QUALITY_TEXTS).encode()).hexdigest()


def perplexity_from_nll(mean_nll: float) -> float:
    return math.exp(mean_nll) if mean_nll < 700 else float("inf")
