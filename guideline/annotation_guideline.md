# Video Annotation Guidelines
## Temporal Segmentation of Vietnamese Cooking Instruction Videos

**Annotation Task:** Temporal Segmentation of Cooking Videos into Seven Action Classes

---

## 1. General Annotation Principles

Annotators must carefully follow these principles before performing any annotation:

1. **One label per time point:** Each time point must be assigned exactly one action label.
2. **Focus on the primary visual action:** Labels must be assigned based on the main action currently being performed, rather than the spoken narration.
3. **Prioritize visual information:** When the spoken narration contradicts the visual content, the visual content takes precedence.
4. **End segments at action pauses:** When an action is completed and a noticeable pause occurs, the current segment should be terminated.
5. **Do not force ambiguous content into an action class:** Segments without a clearly identifiable action should not be artificially assigned to an action category.
6. **Do not annotate non-instructional inserts:** Credits, end screens, channel/subscribe cards, sponsor or advertisement segments, and other non-instructional inserts are not annotated.

### Additional Segmentation Rules

- A segment should only be split when there is a change in the action category. Changes in ingredients or camera angles alone do not constitute sufficient reasons to split a segment if the underlying action label remains unchanged.
- When the same action category involves a transition to a different major cooking step (e.g., a change in the ingredient being processed or the cooking objective), the segment must be split into two separate segments, even if both segments share the same label.

**Example:**
- Cooking chicken → Cooking sauce.
- Both actions belong to the **Cooking** category.
- However, they represent two distinct steps in the cooking process and must therefore be annotated as separate segments.

---

## 2. Introduction

### Definition

Segments that do not involve any food preparation or cooking operations and primarily serve to:

- Introduce the dish.
- Present the content or purpose of the video.
- Communicate with or address the audience.

### Identification Criteria

- The presenter looks directly at the camera.
- No ingredients are being handled or processed.
- The presenter may hold a completed dish while introducing it.

### Positive Examples

- "Today, I am going to show you how to make..."
- Introducing ingredients through verbal explanation without performing any preparation activities.

### Exclusions

- Arranging food on a serving plate (**Plating**).
- Washing or cutting ingredients (**Preparation / Cutting**).

### Special Annotation Rule

When the finished dish is displayed at the beginning of the video alongside an introduction, the segment must still be labeled as **Introduction**. This is because its primary function is to establish the context of the video rather than to represent the final stage of the cooking process.

---

## 3. Preparation

### Definition

Actions involving the initial preparation of raw ingredients, primarily intended to:

- Clean ingredients.
- Perform preliminary processing.
- Prepare ingredients without substantially changing their original structure or shape.

### Identification Criteria

- Washing, sorting, or peeling ingredients.
- Cleaning meat, fish, or vegetables.
- Soaking ingredients or allowing them to drain.

### Positive Examples

- Washing vegetables.
- Peeling shrimp.
- Cleaning fish.

### Exclusions

- Cutting, chopping, or slicing ingredients (**Cutting**).
- Applying seasonings or marinating ingredients (**Marinating / Mixing**).

---

## 4. Cutting

### Definition

Actions that change the shape or size of ingredients using cutting tools.

### Identification Criteria

- A knife and cutting board are used.
- The size or shape of the ingredients is visibly altered.

### Positive Examples

- Slicing onions.
- Mincing garlic.
- Cutting meat into smaller pieces.

### Exclusions

- Tearing ingredients by hand (if the action only involves minor separation, it belongs to **Preparation**).
- Mixing ingredients after cutting (**Marinating / Mixing**).

---

## 5. Marinating / Mixing

### Definition

Actions involving the combination of multiple ingredients or components without the application of heat, primarily intended to:

- Marinate ingredients.
- Prepare sauces or dressings.
- Combine ingredients into a mixture.

### Identification Criteria

- A bowl or mixing container is used.
- Stirring, mixing, or combining ingredients is performed.
- Seasonings are combined with ingredients.

### Positive Examples

- Marinating meat with seasonings.
- Mixing fish sauce, sugar, and vinegar to prepare a sauce.
- Mixing a salad.

### Exclusions

- Adding seasonings directly to food that is currently being cooked (**Seasoning / Cooking**, depending on the action).
- Tasting food and adjusting its flavor (**Seasoning**).

---

## 6. Seasoning

### Definition

Actions intended to adjust the flavor of a dish that is currently being prepared, typically involving:

- Tasting the dish.
- Adding seasonings to modify or balance its flavor.

### Identification Criteria

- Adding seasonings directly to the dish.
- Tasting the food.
- Making comments indicating flavor adjustments, such as "not salty enough" or "add a little more."

### Positive Examples

- Adding salt or sugar to the dish to adjust its flavor.
- Tasting the dish and subsequently adjusting the seasonings.

### Exclusions

- Preparing a separate sauce or seasoning mixture (**Marinating / Mixing**).
- Adding ingredients or seasonings as part of an ongoing cooking operation without an explicit flavor-adjustment action (**Cooking**).

---

## 7. Cooking

### Definition

Actions involving the application of heat to cook or transform ingredients into food.

### Identification Criteria

- A stove, frying pan, or cooking pot is used.
- Visible flames, steam, or other indications of heating are present.
- Stirring or turning ingredients while they are being heated.

### Positive Examples

- Stir-frying vegetables.
- Boiling meat.
- Braising fish.
- Adding sauce to a pan while cooking.

### Exclusions

- Preparing ingredients before cooking.
- Arranging or presenting the finished dish (**Plating**).

---

## 8. Plating

### Definition

Actions involving the final arrangement and presentation of a dish after the cooking process has been completed.

### Identification Criteria

- The food has already been cooked.
- Food is transferred to a serving plate or dish.
- Decorative elements are added to improve presentation.

### Positive Examples

- Transferring cooked food onto a plate.
- Garnishing a dish with chopped scallions or sesame seeds.
- Showing close-up views of the completed dish.

### Exclusions

- Introducing the dish at the beginning of the video (**Introduction**).
- Continuing to cook or heat the food (**Cooking**).

---

## 9. Label Priority Rules for Overlapping Actions

When an action appears to overlap multiple categories, annotators should follow the priority rules below:

| Situation | Preferred Label |
|---|---|
| Mixing seasonings to prepare a sauce | Marinating / Mixing |
| Adding sauce to a pan while it is being heated | Cooking |
| Adding seasonings and tasting the dish to adjust its flavor | Seasoning |
| Using a knife and cutting board to process ingredients | Cutting |
| No food preparation or cooking operation is being performed, and the presenter introduces the dish or addresses the viewer | Introduction |
| Credits, end screens, subscribe cards, advertisements, or other non-instructional inserts | Not annotated |

The primary visual action must always be considered when applying these rules.

---

## 10. Segment Boundary Guidelines

A segment should be terminated when one of the following conditions occurs:

1. **Change in the primary action:** The main action being performed changes to a different action category.
2. **Noticeable pause:** The current action is completed and a clear pause occurs before another action begins.

Additional requirements:

- A segment must not extend across two different types of actions.
- Changes in camera angles or ingredients do not automatically require a new segment.
- Different major cooking steps must be annotated as separate segments, even when they share the same action label.

---

## 11. Quick Reference (Annotation Cheat Sheet)

The following table provides a concise reference to help annotators identify the appropriate action category.

| Action Class | Self-Checking Question |
|---|---|
| Introduction | Is the presenter primarily speaking or introducing the dish rather than performing an action? |
| Preparation | Is the ingredient being cleaned or initially prepared? |
| Cutting | Is a cutting tool being used to change the ingredient's shape or size? |
| Marinating / Mixing | Are multiple ingredients or components being combined? |
| Seasoning | Is the flavor of the dish being tasted or adjusted? |
| Cooking | Is heat being applied to cook the ingredients? |
| Plating | Has the cooking process been completed, and is the dish being arranged or presented? |

---

**End of Annotation Guidelines**