---
name: Parameter Golf architecture explorer
description: A technical field guide to the model and its forward pass.
colors:
  accent: "#ac3916"
  signal: "#ff7846"
  teal: "#26635f"
  blue: "#315e79"
  amber: "#b37826"
  bg: "#f4f0e6"
  surface: "#fcf9f1"
  raised: "#ebe7db"
  line: "#c9c6b9"
  text: "#202925"
  muted: "#4b554f"
  dim: "#5e665e"
  readout: "#212a27"
  on-accent: "#fffaf1"
typography:
  display:
    fontFamily: 'Jost, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "clamp(62px, 6.7vw, 108px)"
    fontWeight: 600
    lineHeight: 0.93
    letterSpacing: "-0.04em"
  title:
    fontFamily: 'Jost, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "21px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.025em"
  body:
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
    fontSize: "14px"
    lineHeight: 1.6
  label:
    fontFamily: '"SFMono-Regular", Consolas, "Liberation Mono", monospace'
    fontSize: "11px"
rounded:
  control: "4px"
  panel: "6px"
spacing:
  inline: "8px"
  group: "12px"
  compact: "16px"
  column: "20px"
  lab: "24px"
components:
  button-primary: {backgroundColor: "{colors.accent}", textColor: "{colors.on-accent}", rounded: "{rounded.control}", padding: "9px 13px"}
  button-quiet: {textColor: "{colors.text}", rounded: "{rounded.control}", padding: "9px 13px"}
  button-step: {textColor: "{colors.text}", rounded: "{rounded.control}", padding: "9px"}
  range: {width: "100%"}
  select: {backgroundColor: "{colors.surface}", textColor: "{colors.text}", rounded: "{rounded.control}", padding: "7px 9px"}
  tab-selected: {textColor: "{colors.accent}", padding: "21px 0"}
  tag: {textColor: "{colors.muted}", typography: "{typography.label}", rounded: "{rounded.control}", padding: "4px 7px"}
  panel: {backgroundColor: "{colors.surface}", rounded: "{rounded.panel}"}
---

# Design System: Parameter Golf architecture explorer

## Overview

**Creative North Star: "The research station"**

The architecture explorer pairs an illustrated lakeside station with the instruments inside it. The orange of the building carries into the controls and the circuit traces.

Warm paper, fine rules and precise labels keep dense diagrams legible. Each lab places its explanation close to the layer or quantity the reader can change.

**Key Characteristics:**
- A charcoal strip of model measurements
- Circuit paths on a dotted grid
- Source references beside the relevant operation

## Colors

**Primary.** Burnt orange marks actions, links and the active path. Bright orange highlights icons on charcoal.

**Secondary.** Lake teal traces skip connections and identifies decoder layers. Slate blue marks residual paths, shared weights and product-key memory. Amber picks out control parameters in the layer breakdown.

**Neutral.** Cream panels sit on warm paper. Use dark ink for names, muted ink for explanations and fine gray rules between rows.

**The path rule.** Pair color with line style. Draw the main route solid and secondary connections dashed.

## Typography

Jost sets the title, panel headings and tabular readouts. System sans handles instructions. Use monospace for code, tensor shapes, source lines and table values.

## Layout

Center the workspace within 1500px. Keep the inspector alongside the diagram with a 20px gap. At 920px and below, stack the inspector and release its sticky positioning. At 760px and below, put the illustration below the title, arrange measurements in two columns and shorten tab labels.

## Elevation & Depth

Separate panels with borders. A soft shadow lifts the model selector above the landscape. Keep survey marks aligned with the illustration as it moves and honor reduced motion.

## Shapes

Use small corner radii on controls and panels. Reserve circles for status lights, moving points and switch knobs.

## Components

- **Controls.** Fill the main action with burnt orange. Outline secondary and step buttons. Give keyboard focus a visible outline.
- **Index.** Keep tabs visible as the page scrolls. Underline the selected tab and repeat its color in the icon and label.
- **Inspector.** Place a heading above ruled rows, with labels on the left and values on the right.
- **Tags.** Identify illustrative scores and hypothetical configurations beside the lab introduction.

## Do's and Don'ts

- **Do** keep the line legend and layer labels readable when motion is off.
- **Don't** present illustrative scores as measurements from the selected model.
