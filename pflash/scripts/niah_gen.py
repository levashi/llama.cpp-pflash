#!/usr/bin/env python3
"""Needle-in-a-Haystack case generator for PFlash scoring validation (v2).

Varied haystack (large sentence pool), unique needle at a configurable
position, query at the end. Needle text is crafted so its tokens DO NOT
overlap generic haystack n-grams.
"""
import argparse
import random

# Large pool of varied sentences (no repeated text within the haystack)
SENTENCES = [
    "The mineralogical survey identified three distinct strata beneath the northern ridge.",
    "A stationary front lingered over the coastal plain, delaying the harvest by two weeks.",
    "The ornithologist cataloged the flight patterns of twelve migratory species this season.",
    "Hydraulic fracturing operations require meticulous monitoring of wellhead pressures.",
    "The historical society restored the Victorian conservatory using period-appropriate glass.",
    "Cryptographic protocols rely on the computational hardness of integer factorization.",
    "The glacier's terminus retreated four hundred meters over the past decade.",
    "Seasonal workers arrived at dawn to begin the apple harvest in the eastern orchards.",
    "The spectrometer detected trace amounts of argon in the atmospheric sample.",
    "Maritime law distinguishes sharply between salvage rights and general average claims.",
    "The calligrapher spent three months reproducing the illuminated manuscript's initials.",
    "Perovskite solar cells have demonstrated efficiency gains of two percent this quarter.",
    "The seismograph registered a minor tremor originating forty kilometers offshore.",
    "Conservation efforts focus on the breeding grounds of the endangered river otter.",
    "The patent describes a novel method for low-temperature desalination of brackish water.",
    "Archaeologists dated the pottery shards to the late bronze age using thermoluminescence.",
    "The wind farm's capacity factor improved after the turbine blade retrofits were completed.",
    "Quantum error correction codes require a significant overhead of physical qubits.",
    "The oratorio was performed for the first time in two centuries at the cathedral.",
    "Soil samples from the floodplain show elevated concentrations of agricultural runoff.",
    "The navigation system triangulated the vessel's position using three coastal beacons.",
    "Meteorologists revised the storm track forecast after the latest satellite pass.",
    "The conservator stabilized the oil painting using a careful process of humidification.",
    "Ammonia synthesis remains one of the most energy-intensive processes in chemical industry.",
    "The wildlife corridor connects two fragmented habitats across the agricultural valley.",
    "Autonomous underwater vehicles mapped the thermal vents along the mid-ocean ridge.",
    "The librettist adapted the novel into a three-act opera over the course of a year.",
    "Drought-resistant cultivars show promise for rain-fed agriculture in arid regions.",
    "The treaty established a framework for joint management of the transboundary aquifer.",
    "Vintners harvested the grapes at night to preserve their acidity in the warm climate.",
    "The observatory's new spectrograph will measure redshift distributions at high precision.",
    "Coral restoration teams transplant nursery-grown fragments onto degraded reef structures.",
    "The cartographer revised the nautical charts after the latest bathymetric survey.",
    "Electrochemical storage systems balance energy density against cycle life and cost.",
    "The philologist traced the dialect's vowel shifts to population movements in the eighteenth century.",
    "Insulin production through recombinant DNA technology transformed diabetes treatment.",
    "The dam's sediment traps require dredging every five years to maintain capacity.",
    "Stable isotope analysis revealed the migratory origins of the sampled fish populations.",
    "The play's first act was performed against a minimalist set of wooden scaffolding.",
    "Fiber-optic sensors embedded in the bridge deck monitor structural strain in real time.",
    "The agronomist compared yields across three fertilizer regimes over two growing seasons.",
    "Balloon-borne instruments measure cosmic ray flux at stratospheric altitudes.",
    "The treaty's arbitration clause requires both parties to submit disputes to a neutral panel.",
    "Mangrove restoration projects stabilize shorelines while providing nursery habitat for fish.",
    "The watchmaker hand-assembles each chronometer movement, regulating it across five positions.",
    "Geothermal heat pumps exploit the stable temperature of the shallow subsurface.",
    "The expedition mapped the cave system's passageways using lidar scanning equipment.",
    "Synthetic biology approaches engineer microbial strains for sustainable chemical production.",
    "The archivist digitized the collection's index cards, preserving the original card catalog.",
    "Wind shear alerts prompted the flight crew to modify their approach profile.",
    "The metallurgist alloyed the steel with vanadium to improve its fatigue resistance.",
    "Coastal wetlands buffer storm surges while filtering pollutants from upland runoff.",
    "The gazetteer compiled place names from five centuries of administrative records.",
    "Neural prosthetics convert neural activity into commands for assistive devices.",
    "The vintner's cellar maintained a constant temperature through the summer months.",
    "Robust statistics reduce the influence of outliers when estimating population parameters.",
    "The lighthouse keeper maintained the fresnel lens and its rotating mechanism daily.",
    "Sediment cores from the lake bed preserve a continuous record of regional climate.",
    "The opera company staged the premiere with period instruments and original staging.",
    "Microbial fuel cells generate electricity while treating organic wastewater.",
    "The surveyor established the property boundaries using geodetic reference points.",
    "Heat treatment schedules determine the microstructure and hardness of tool steels.",
    "The reserve's fire management plan combines prescribed burns with fuel breaks.",
    "Passive acoustic monitoring detects whale vocalizations across the continental shelf.",
    "The translator worked from the original Greek, consulting three critical editions.",
    "Vertical farming systems recirculate nutrient solutions to minimize water consumption.",
    "The tribunal's ruling established a precedent for transboundary pollution liability.",
    "Asteroid spectroscopy reveals the surface composition of near-earth objects.",
    "The distillery aged the single malt in ex-bourbon casks for a minimum of twelve years.",
    "Coastal radar systems track vessel traffic through the approaches to the harbor.",
    "The geneticist identified a marker associated with disease resistance in the cultivar.",
    "Kinetic energy recovery systems capture braking energy in hybrid rail vehicles.",
    "The curators arranged the exhibition to trace the artist's development chronologically.",
    "Salt marsh plants tolerate tidal flooding through specialized root oxygenation.",
    "The economist modeled the elasticity of demand for the regional transit network.",
    "Photonic integrated circuits route signals using compact waveguide arrays.",
    "The saddler's workshop produced harnesses, saddles, and bridles for the cavalry regiment.",
    "Desertification monitoring combines satellite imagery with ground-based transects.",
    "The philharmonic premiered the concerto with its dedicatee as soloist.",
    "Advanced oxidation processes degrade persistent organic pollutants in wastewater.",
    "The farm's irrigation schedule is tuned to evapotranspiration estimates from weather data.",
    "Interferometric synthetic aperture radar measures millimeter-scale ground deformation.",
    "The bookseller's catalog listed first editions annotated by their original owners.",
    "Thermoelectric generators convert waste heat into usable electricity for remote sensors.",
    "The reserve's grazing plan mimics the movement patterns of native ungulate herds.",
    "Electron microscopy revealed the catalyst's surface structure at atomic resolution.",
    "The choir rehearsed the motet's intricate polyphony under the director's guidance.",
    "Blue carbon ecosystems sequester carbon in their sediments at significant rates.",
    "The railroad's ruling gradient determined the maximum train length on the route.",
    "Computational fluid dynamics simulations optimize the hull design for fuel efficiency.",
    "The genealogist traced the family line through parish registers and probate records.",
    "Oyster reef restoration improves water clarity and provides habitat for juvenile fish.",
    "The telescope's adaptive optics system compensates for atmospheric turbulence.",
    "Anaerobic digesters convert agricultural residues into biogas for combined heat and power.",
    "The exhibition catalog reproduces all sixty paintings with scholarly commentary.",
    "Precision agriculture uses soil sensors to guide variable-rate fertilizer application.",
    "The violinmaker selected aged spruce for the instrument's soundboard.",
    "Radar altimetry satellites measure sea level rise with millimeter accuracy.",
    "The apiary's hives are positioned to maximize forage from the surrounding meadows.",
    "Structural color in butterfly wings arises from microscopic surface architecture.",
    "The port authority dredged the shipping channel to restore its design depth.",
    "Aqueous rechargeable batteries offer a safer alternative to organic electrolytes.",
    "The meteorite's isotopic composition suggests an origin in the outer asteroid belt.",
    "Crop rotation with legumes reduces the need for synthetic nitrogen fertilizers.",
    "The auditorium's acoustic design uses diffusive panels to balance reverberation.",
    "Long-read sequencing assembles complex genomic regions that short reads cannot resolve.",
    "The weir's fish ladder allows salmon to bypass the hydroelectric facility.",
    "Radio interferometry combines signals from multiple antennas to achieve high resolution.",
    "The cooperative markets its olive oil under a protected geographical indication.",
    "Evapotranspiration models integrate radiation, humidity, wind, and soil moisture.",
    "The conservatory's palm house dates from the mid-nineteenth century.",
    "Battery thermal management systems maintain cell temperatures within safe limits.",
    "The survey recorded nesting pairs of terns along the barrier island's north beach.",
    "Stochastic resonance can enhance weak signal detection in nonlinear systems.",
    "The vineyard's terraced slopes face south to maximize afternoon sunlight.",
    "Unmanned aerial vehicles inspect the transmission line corridors for vegetation encroachment.",
    "The textile mill's looms were converted to electric power at the turn of the century.",
    "Ocean current models couple atmospheric forcing with thermohaline circulation.",
    "The herbarium holds specimens collected by expeditions over the past two centuries.",
    "Ceramic matrix composites withstand higher temperatures than superalloys.",
    "The estuary's nursery habitats support commercially important fish species.",
    "Frequency-domain analysis isolates the harmonic components of the vibration signal.",
    "The foundry casts bronze sculptures using the lost-wax technique.",
    "Permafrost thaw releases methane and carbon dioxide from previously frozen soils.",
    "The observatory's dome shutter is operated by a century-old clockwork mechanism.",
    "Protein folding simulations explore the conformational landscape of the polypeptide.",
    "The irrigation district allocates water rights according to seniority and use.",
    "Dye-sensitized solar cells perform well under diffuse light conditions.",
    "The manuscript's colophon records the scribe's name and the completion date.",
    "Bivalve filtering rates are monitored as an indicator of estuarine health.",
    "The roller coaster's design balances thrill elements with safety engineering.",
    "Isotope dilution mass spectrometry provides reference measurements for analytical chemistry.",
    "The paleontologist reconstructed the sauropod's gait from preserved trackways.",
    "Hydroponic lettuce production recirculates water with minimal nutrient loss.",
    "The chamber ensemble performed the work with the composer present in the audience.",
    "Seismic reflection surveys map the subsurface structure of sedimentary basins.",
    "The dye house's wastewater is treated to remove heavy metals before discharge.",
    "Statistical downscaling projects regional climate impacts from global models.",
    "The carillon's bells are played from a baton keyboard in the tower's upper room.",
    "Antimicrobial peptides offer a potential alternative to conventional antibiotics.",
    "The reservoir's drawdown schedule balances flood control with recreational use.",
    "Machine vision systems inspect manufactured components for surface defects.",
    "The atelier's restoration workshop conserves gilded frames using traditional techniques.",
    "Carbon capture and storage facilities inject compressed carbon dioxide into deep aquifers.",
    "The observatory's radio telescope tracks pulsars with microsecond timing precision.",
    "Erosion control blankets stabilize slopes during the establishment of vegetation.",
    "The opera's libretto weaves together three narrative threads across two acts.",
    "Perovskite quantum dots show narrow emission spectra for display applications.",
    "The mill's waterwheel was restored to working order for the heritage festival.",
    "Ground-penetrating radar surveys detect buried utilities without excavation.",
    "The thalweg's position in the river channel shifts with seasonal discharge patterns.",
    "Bioremediation strategies use native microorganisms to degrade hydrocarbon spills.",
    "The planetarium's projector was replaced with a digital system last year.",
    "Sodium-ion batteries are being developed as a low-cost complement to lithium systems.",
    "The treaty's monitoring provisions require annual reporting by all signatories.",
    "Airborne lidar scans the forest canopy to estimate biomass and carbon stocks.",
    "The printmaker's edition of etchings was limited to forty impressions.",
    "Wave energy converters are tested at a grid-connected facility off the coast.",
    "The archaeomagnetic dating technique relies on the secular variation of the field.",
    "Green roofs reduce stormwater runoff while moderating building temperatures.",
    "The philatelist organized the collection by issuing country and perforation type.",
    "Microarray experiments profile gene expression across thousands of loci simultaneously.",
    "The canal's flight of locks raises vessels over eighty meters in elevation.",
    "Superconducting magnets generate the intense fields required for fusion experiments.",
    "The arboretum's collection focuses on species native to the temperate zone.",
    "Halide perovskite films are deposited using scalable slot-die coating methods.",
    "The conservator's report documents the painting's condition and treatment history.",
    "Borehole heat exchangers are grouted to prevent cross-contamination of aquifers.",
    "The ensemble's recording captured the hall's natural reverberation with minimal processing.",
    "Tidal stream turbines are anchored to the seabed in high-velocity current zones.",
    "The genetic diversity of the crop's wild relatives informs breeding programs.",
    "Optical tweezers manipulate microscopic particles using focused laser beams.",
    "The port's breakwater was extended to reduce wave action in the outer harbor.",
    "Pyrolysis converts biomass into bio-oil, char, and synthesis gas.",
    "The mapmaker's copper plates were engraved in reverse for printing.",
    "Acoustic tomography images the ocean interior using sound propagation paths.",
    "The nature reserve's management plan balances public access with habitat protection.",
    "Fast-charging protocols modulate current and voltage to minimize battery degradation.",
    "The vault's ceiling frescoes were cleaned using laser ablation techniques.",
    "Drainage basins respond to storm events with characteristic lag times.",
    "The winery's barrel room maintains humidity to limit evaporation losses.",
    "Fluorescence microscopy localizes proteins within living cells.",
    "The lighthouse's fog signal sounds every thirty seconds during reduced visibility.",
    "Rechargeable zinc-air batteries promise high energy density at low cost.",
    "The estuary's salinity gradient shapes the distribution of benthic communities.",
    "Multispectral imaging detects crop stress before it is visible to the eye.",
    "The orchestra's wind section tuned to the principal oboe's A.",
    "Drip irrigation systems deliver water directly to the root zone.",
    "The storm's central pressure deepened rapidly as it crossed the warm current.",
    "Neutron scattering probes the atomic structure of materials under varying conditions.",
    "The cooperative's cold storage facility extends the market season for growers.",
    "Galvanized steel resists corrosion through a sacrificial zinc coating.",
    "The glacier's equilibrium line altitude has risen steadily over the observation period.",
    "Ultraviolet photoelectron spectroscopy characterizes the electronic structure of surfaces.",
    "The botanical garden's alpine house replicates high-elevation growing conditions.",
    "Variable-speed pumps match energy use to irrigation demand.",
    "The census of breeding birds uses point counts along standardized transects.",
    "Pyroelectric sensors detect infrared radiation through temperature-dependent polarization.",
    "The whaling logbook's entries document the vessel's course and catch over three years.",
    "Constructed wetlands polish effluent from secondary wastewater treatment.",
    "The anemometer's cup assembly is calibrated in a wind tunnel annually.",
    "Hydrologic models simulate the interplay between groundwater and surface water.",
    "The atelier's lithography press dates from the early twentieth century.",
    "Solid-state batteries replace liquid electrolytes with inorganic conductors.",
    "The reserve's ranger station runs entirely on solar power with battery storage.",
    "Stable carbon isotopes in tree rings record past drought frequency.",
    "The marina's floating docks rise and fall with the tide.",
    "Contextual bandit algorithms balance exploration and exploitation in recommendation systems.",
    "The herpetologist surveyed the reserve's amphibian populations after the breeding season.",
    "Vacuum distillation processes temperature-sensitive compounds at reduced pressure.",
    "The observatory's seeing monitor quantifies atmospheric turbulence in real time.",
]

def make_haystack(n_chars: int, rng: random.Random) -> str:
    sentences = list(SENTENCES)
    rng.shuffle(sentences)
    parts = []
    total = 0
    while total < n_chars:
        s = sentences.pop(0) if sentences else rng.choice(SENTENCES)
        parts.append(s + "\n")
        total += len(s) + 1
    return "".join(parts)

def make_needle(idx: int, rng: random.Random) -> str:
    code = f"{rng.randint(10000, 99999)}-{rng.randint(10000, 99999)}"
    return f"The access key for the {['quantum','photon','graviton','neutrino','tachyon'][idx % 5]} vault is {code}."

def build_case(args):
    rng = random.Random(args.seed)
    hay_chars = max(200, int(args.tokens * 3.2) - args.query_chars * 4)
    hay = make_haystack(hay_chars, rng)
    needle = make_needle(args.needle_id, rng)
    pos = min(len(hay), int(len(hay) * args.needle_pos))
    hay = hay[:pos] + needle + "\n" + hay[pos:]
    query = (
        f"Based on the text above, what is the access key for the "
        f"{['quantum','photon','graviton','neutrino','tachyon'][args.needle_id % 5]} vault? "
        f"Answer with the exact key."
    )
    return hay + "\n\n" + query, needle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--needle-pos", type=float, default=0.5)
    ap.add_argument("--needle-id", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="/tmp/pflash-results/niah.txt")
    ap.add_argument("--query-chars", type=int, default=200)
    args = ap.parse_args()
    prompt, needle = build_case(args)
    with open(args.out, "w") as f:
        f.write(prompt)
    with open(args.out + ".needle", "w") as f:
        f.write(needle)
    print(f"wrote {args.out}: {len(prompt)} chars, needle pos {args.needle_pos}, seed {args.seed}")
    print(f"needle: {needle}")

if __name__ == "__main__":
    main()
