# Waveform budget in 0.7.0

Set `EnergyBudgetInputs::dwell` to `DwellPattern::default()` for the previous unity sine.
The budget and `compare_pulsers_with_dwell` both use the catalog operating point and
the same settling and loss calculation. The comparison assumes 56 Ω. A board
budget accepts the actual series resistance. Specify the physical rail-to-rail
swing in each tile profile.

For N levels, a nearest-level sine of peak m times the outer amplitude crosses
the highest midpoint only for m > (N−2)/(N−1). The model allows m up to one.
Choose the actual smaller staircase and swing explicitly if a rail is skipped.
Use `Angles` for strictly increasing first-quarter switch angles in radians.
The model supports monotone quarter-wave staircases, excluding arbitrary PI-SHE
sequences, additional reversals, and cycle-to-cycle modulation.

Only the available settling time changes when the same levels and edges are
retained. A 2 MHz three-level waveform gives 83.33 ns minimum dwell at unity
and 125 ns at m = 1/√2 (90° conduction). A 433 Ω path with a 50 pF load
takes 99.70 ns to settle to 1%. The first budget fails and the second passes.
Never interpret a rejected full-swing estimate as delivered power.

## Synthetic comparison

These are calculated watts per active channel at 150 Vpp, 2 MHz, 50 pF, 56 Ω,
50% burst duty and a nominal 1 W resistor. Device heat includes the catalog
gate-charge estimates and a 5 nC recovery assumption. No hardware was tested.

| Part and waveform | Device W | Resistor W | Signed margin W |
| --- | ---: | ---: | ---: |
| HV7355 pulse, two levels | 1.118466 | 0.856534 | +0.143466 |
| HV7360, three levels, unity or 90° | 0.883468 | 0.504032 | +0.495968 |
| STHVUP32, three levels, ground clamp | 1.022219 | 0.405781 | +0.594219 |

The reference integrates R·I dq over each switch transition, with current limited
by the selected path and dq = C dv. The Electra test independently solves the
linear divider. At 57.5% duty the HV7355 nominal margin drops to 0.014986 W.
Actual component tolerances, board temperature, pulse ratings and transducer
impedance would be needed for hardware qualification.

## Manufacturer scope

- [Microchip HV7355 DS20005896A](https://ww1.microchip.com/downloads/aemDocuments/documents/OTH/ProductDocuments/DataSheets/HV7355-8-Channel-High-Speed-Unipolar-1.5A-150V-Ultrasound-Pulser-Data-Sheet-20005896A.pdf) gives 0.5 A minimum saturation
  current and 18 Ω typical on each CW path in its DC table. The features list
  ±300 mA and Table 3-3 gives 13 Ω on the N path. The model uses the DC table.
  A saturation figure does not establish continuous current capability.
- [ST STHVUP32 DB4798](https://www.st.com/resource/en/data_brief/sthvup32.pdf) gives 23 Ω and 0.64 A peak for the ground
  clamp. The catalog assumes it handles both transitions ending at zero.
  Rail resistance and recycling efficiency remain estimates. Timing fields
  report the matched edge and dwell with the largest utilization ratio.
- [ST STHV748S](https://www.st.com/resource/en/data_brief/sthv748s.pdf) specifies a separate ±0.6 A CW bridge. Its resistance
  is absent from the brief. The clamp and T/R switch values cannot characterize
  that bridge, so numeric comparisons exclude that CW mode.
