# Provenance of the benchmark networks

None of these models was built here, and none is calibrated. Each is a
third-party SWMM model with an LID layout and a design storm added. Nothing in
this benchmark supports a claim about a real catchment.

| network | label | source | licence of the source |
|---|---|---|---|
| `theta` | Theta | pystorms 1.0.0 (kLabUM) | GNU GPL-3.0 |
| `zeta` | Astlingen | pystorms 1.0.0, after the Astlingen benchmark of Schütze et al. | GNU GPL-3.0 |
| `gamma` | Gamma | pystorms 1.0.0 | GNU GPL-3.0 |
| `epsilon` | Epsilon | pystorms 1.0.0 | GNU GPL-3.0 |
| `beta` | Beta | pystorms 1.0.0 | GNU GPL-3.0 |
| `lancaster` | Lancaster | EPA SWMM distribution example RUNOFF3, Steven's Avenue Drainage District, Lancaster PA | US public domain |

pystorms is cited as Rimer SP, Mullapudi A, Troutman SC, et al. (2023) pystorms: a
simulation sandbox for the development and evaluation of stormwater control
algorithms. *Environmental Modelling & Software* 162:105635.
<https://doi.org/10.1016/j.envsoft.2023.105635>

## Identification against the pystorms scenario descriptions

Each model was checked against the network pystorms publishes for that scenario,
using the control assets and the total subcatchment area read from the `.inp`:

| network | pystorms describes | control assets found | area from the .inp | agrees |
|---|---|---|---|---|
| `theta` | 2 km2 idealised separated stormwater, 2 storage basin outlets | 2 storage | 2.00 km2 | yes |
| `zeta` | 1.8 km2 combined and separated, Astlingen benchmark, 4 storage basin outlets | 4 storage | 1.80 km2 | yes |
| `beta` | 1.3 km2 separated stormwater, tidally influenced river; 1 basin outlet, 1 pump, 1 inline dam | 3 storage, 1 pump, 1 weir | 1.31 km2 | yes |
| `epsilon` | 67 km2 highly urban combined sewer, 11 in-line storage dams | 12 storage, 11 weirs | 67.29 km2 | yes |
| `gamma` | 4 km2 highly urban separated stormwater, 11 detention pond outlets | 11 storage, 11 orifices | **0.83 km2** | assets yes, area no |

**The gamma area does not match and the discrepancy is not ours.** The model is
unambiguously pystorms gamma: it carries exactly the 11 storage nodes and 11
orifices that pystorms describes as its 11 detention pond outlets. But the 19
subcatchments in the distributed `.inp` total 205.95 acres, that is 83.3 ha or
0.83 km2, against the 4 km2 that the pystorms documentation gives for the
scenario. We report the area the model actually contains, because that is the
area the simulation routes runoff over and therefore the area every result here
depends on. Anyone comparing Table 1 of the paper with the pystorms description
should expect this difference. We have not established which figure the pystorms
authors intended; the most likely explanation is that 4 km2 refers to the wider
catchment extent rather than to the sum of the modelled subcatchments.

Beta is described by pystorms as having a tidally influenced receiving river. We
checked whether that drives its flooding: with zero rainfall the model floods
exactly 0 m3 at every simulation window, so the flood volumes reported here are
rainfall-driven.


## What was changed, and why

1. **LID layout added.** Each subcatchment receives a maximum green roof,
   permeable pavement and bioretention area, as fixed shares of its impervious
   area (45%, 16.5% and 1.28%). The optimiser scales these down; it can never
   scale them up, so a design cannot exceed physical availability.
2. **Imperviousness recomputed.** Area converted to LID is removed from the
   non-LID remainder's impervious percentage, so total impervious area is
   conserved rather than silently increased.
3. **Design storm substituted.** All rain gauges are pointed at one 2 h Chicago
   hyetograph of 110 mm at a 5 min step.
4. **Simulation window set** per network, 12 h or 24 h, by extending until
   total flood volume changed by less than 1%.
5. **Beta's subcatchment widths corrected.** The source model carries
   `width = 1` for all 165 subcatchments, a placeholder implying overland flow
   paths with a median of 19.3 km. Left uncorrected, Beta's maximum-LID flood
   reduction is 96.4%, of which about 43 percentage points is that artefact.
   Widths here use the square-subcatchment fallback, `sqrt(area)`, giving a
   median flow path of 77 m. **This is the one change that alters the source
   model's hydraulics**, and it is why Beta's results should be read with that
   in mind.

## Known continuity issues

SWMM's own continuity accounting is not clean on every configuration:

- Lancaster at full LID coverage shows a runoff continuity error near 4%, above
  the usual 2% guideline. It does not respond to a tighter time step or a
  longer window, and the flood volume is identical at 12, 24 and 36 h, so the
  objective is stable while the runoff accounting is not.
- Astlingen and Beta exceed 2% flow-routing continuity on some high-coverage
  designs.

These are reported rather than fixed. An optimisation benchmark needs a stable
objective, which these models have; it does not need a defensible water
balance, which some of them do not.

## A network that was excluded

EPA example RUNOFF46 (Broward County) was prepared and then left out of the
six: with 4 subcatchments over 6 ha it has a numerical noise floor of 7.64%,
several times any algorithmic difference worth measuring, and maximum LID
removes 99.8% of its flooding at 90 mm, so its objective saturates. It is a
useful control and a poor benchmark member.
