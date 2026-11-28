"""Probe models of the simulation engine, see the design of the engine.

`PROBE` covers every row of the table of roadrunner operations of the design:
initial assignments on species and parameters which depend on parameters, a
parameter with an assignment rule, a species with only substance units and a
compartment whose size is not one.
"""

from typing import Any

import antimony
import numpy as np

from sbmlsim.engine import Engine
from sbmlsim.model import RoadrunnerSBMLModel, SBMLModel
from sbmlsim.simulator import Simulator

PROBE = """
model probe
  compartment C = 2;
  species A in C; species B in C;
  substanceOnly species X in C;
  a0 = 1; b0 = 1; k1 = 0.8; k2 = 0.6; f = 2
  kk := 3*f
  pinit = 2*f
  A = a0; B = b0; X = 3*pinit
  J1: A -> B; k1*A
  J2: B -> A; k2*B
end
"""

#: a pre-initialization formula reads parameters: `q` is set, `p` follows it
#: by an initial assignment, `u` is unrelated, `rq` and `rp` follow `q` and `p`
#: by assignment rules and `rc` and `ra` the concentration and the amount of
#: `S`, whose compartment `c` is set
PREINIT_FORMULAS = """
model preinit_formulas
  compartment c = 1
  species S in c
  S = 2
  q = 1
  p = 2 * q
  u = 7
  rq := 3 * q
  rp := 3 * p
  rc := S
  ra := S * c
  y = 0
  k = 0.1
  J: S -> ; k * S
end
"""


def sbml(model: str = PROBE) -> str:
    """Get the SBML of an antimony model.

    Args:
        model: the antimony model.

    Returns:
        The SBML of the model.

    Raises:
        ValueError: if antimony cannot read the model.
    """
    antimony.clearPreviousLoads()
    if antimony.loadAntimonyString(model) < 0:
        raise ValueError(antimony.getLastError())
    return antimony.getSBMLString(antimony.getMainModuleName())


def sbml_minutes() -> str:
    """Get the probe model with the time unit minute and a dose in mg."""
    import libsbml

    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml())
    model: libsbml.Model = doc.getModel()
    minute = model.createUnitDefinition()
    minute.setId("minute")
    unit = minute.createUnit()
    unit.setKind(libsbml.UNIT_KIND_SECOND)
    unit.setMultiplier(60.0)
    unit.setScale(0)
    unit.setExponent(1)
    mg = model.createUnitDefinition()
    mg.setId("mg")
    unit = mg.createUnit()
    unit.setKind(libsbml.UNIT_KIND_GRAM)
    unit.setMultiplier(1.0)
    unit.setScale(-3)
    unit.setExponent(1)
    model.setTimeUnits("minute")
    model.getParameter("f").setUnits("mg")
    return libsbml.writeSBMLToString(doc)


#: states of every kind: concentration species in a normal and in a degenerate
#: compartment, an amount species, a parameter with a rate rule, a species
#: with an assignment rule and a boundary species, which are no states
TOLERANCE_PROBE = """
model tolerances
  compartment C = 2; compartment U = 1e-12;
  species A in C; species S in U; substanceOnly species X in C;
  species Y in C; $Bnd in C;
  A = 1; S = 0; X = 3; Bnd = 1; D = 5
  Y := 2*A
  D' = -0.1*D
  J1: A -> X; 0.5*A
  J2: A -> S; 0.1*A
end
"""


#: a concentration species in a compartment whose volume follows the
#: parameter `f` by an initial assignment, as the organs of a model follow
#: its body weight; the absolute tolerance of `A` is the concentration
#: tolerance times the volume
VOLUME = """
model volume
  compartment C
  f = 1
  C = 2*f
  species A in C = 1
  J: A -> ; A
end
"""

#: a concentration species `A` and a substance species `N` in a compartment
#: whose size follows the parameters `V` and `f` by an initial assignment and
#: `V` the parameter `g` by a second one, so the size of `c` follows `g` two
#: initial assignments deep: a pre-initialization of `f` or of `g` changes the
#: volume without naming the compartment, which sbmlsim-core converts a
#: concentration with, see `tests/simulator/test_simulator_core.py`
INDIRECT_VOLUME = """
model indirect_volume
  g = 1
  V = 2*g
  f = 1
  compartment c
  c = V*f
  species A in c = 5
  substanceOnly species N in c = 6
  k = 0.1
  J: A -> ; k*A
end
"""

#: a concentration species in a compartment whose initial assignment reads an
#: assignment rule of the body weight, as the extracellular fluid of the HCTZ
#: model of pkdb_models: roadrunner's resetAll computes the amount of `S` in
#: the last bits from the body weight set before the reset (`BW = 70.46`:
#: 95.2875 instead of 95.28750000000002, #303)
VOLUME_OF_A_RULE = """
model volume_of_a_rule
  BW = 75
  f_TBW = 0.55
  f_ECF = 0.33
  ECF := f_ECF*f_TBW*BW
  compartment V
  V = 0.05*ECF
  species S in V = 140
  J: S -> ; 0.1*S
end
"""

#: a body weight after which roadrunner's resetAll misses the amount of `S`
#: of `VOLUME_OF_A_RULE` as loaded in the last bits
OTHER_BODY_WEIGHT = 70.45995681845807

#: a rate which switches at a time by a piecewise, a trigger of CVODE's root
#: finding which roadrunner 2.10 drops from an instance it takes from its
#: cache in the process (#313)
PIECEWISE_SWITCH = """
model piecewise_switch
  compartment C = 1
  species A in C = 10
  k := piecewise(2, time < 3.3, 0.5)
  J: A -> ; k*A
end
"""

#: a concentration species in the blood of the rest of the body, whose volume
#: is an assignment rule of the volume fractions of the organs, as in the
#: acetaminophen model of pkdb_models: roadrunner stores the amount of `S` and
#: reads and writes it through the current volume of `V`, so the amount a
#: reset computes with the fractions of the simulation before differs in the
#: last bits where the restore cannot see it (#318)
VOLUME_OF_THE_REST = """
model volume_of_the_rest
  BW = 75
  FVgu = 0.0171; FVki = 0.0044; FVli = 0.021; FVlu = 0.0076
  FVsp = 0.0026; FVpa = 0.01; FVve = 0.0514; FVar = 0.0257
  Fblood = 0.02
  FVre := 1 - (FVgu + FVki + FVli + FVlu + FVsp + FVpa + FVve + FVar)
  Vre := BW*FVre
  compartment V
  V := Vre*Fblood
  species S in V = 0.75
  J: S -> ; 0.1*S
end
"""

#: values of `FVpa` of `VOLUME_OF_THE_REST` after which a point with
#: `FVpa = 0.005` differed from the point alone in the last bits (#318)
FRACTIONS_BEFORE = (0.015, 0.06105694180095081, 0.030671477163201098)

#: two events which fire at the time 0 with a delay, case 01757 of the SBML
#: Test Suite: `E1` sets `P1 = 5` at 1.3, `E0` squares it at 2.5, so `P1` is
#: 25 from 2.5 on
EVENTS_AT_T0 = """
model events_at_t0
  P1 = 3/2
  E0: at 2.5 after (P1 > 1), t0=false, fromTrigger=false: P1 = P1^2
  E1: at 1.3 after (P1 > 1), t0=false: P1 = 5
end
"""

#: an event with a delay and a floating species of an assignment rule, for
#: which `RoadRunner.regenerateModel` of libroadrunner 2.10 could not restore
#: a vector of absolute tolerances (`setIndividualTolerance` raised for `R`)
DELAYED_EVENT_RULE = """
model delayed_event_rule
  compartment C = 1
  species A in C = 1
  species R in C
  R := 2*A
  J: A -> ; 0.1*A
  E: at 1.0 after (time > 0.5): A = A + 1
end
"""

#: every kind of species in a compartment whose size follows the body weight
#: `BW` by an initial assignment: a species of a reaction `F`, of an
#: assignment rule as a concentration `R` and as an amount `NR`, of a rate rule
#: `RR`, of an initial assignment `I`, a boundary species `B` and an amount
#: species `N`; roadrunner refuses to set a species of an assignment rule
#: (#300)
SPECIES_KINDS = """
model species_kinds
  BW = 75
  compartment V
  V = 0.2*BW
  species F in V = 2
  species R in V
  R := 3*F
  species RR in V = 1
  RR' = 0.1
  species $B in V = 4
  species I in V
  I = 2*F
  substanceOnly species N in V = 6
  substanceOnly species NR in V
  NR := 2*F
  k = 0.1
  J: F -> ; k*F
end
"""


#: a species which grows as `S' = k S^2` and goes to infinity at the time
#: `1 / (k S0)`: the integration up to the time 1 fails for `k = 2` and works
#: for `k = 0.1`
BLOWUP = """
model blowup
  compartment C = 1
  species S in C = 1
  k = 0.1
  J: -> S; k*S^2
end
"""


def auc_of_c(time: np.ndarray, values: dict[str, Any]) -> float:
    """A custom observable: the trapezoidal area under `[C]`."""
    return float(np.trapezoid(values["[C]"], time))


def doubled(time: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """A custom timecourse: twice `[C]`."""
    return 2.0 * values["[C]"]


def scalar_of_peak(time: np.ndarray, values: dict[str, Any]) -> float:
    """A custom observable of a value per simulation, which must be a float."""
    peak = values["peak"]
    if not isinstance(peak, float):
        raise TypeError(f"the value per simulation is no float: {peak!r}")
    return peak + 1.0


def last_value(time: np.ndarray, values: dict[str, Any]) -> float:
    """A custom observable: the last value of `S`."""
    return float(values["S"][-1])


def fails_for_large_k1(time: np.ndarray, values: dict[str, Any]) -> float:
    """A custom observable which fails for a point whose `k1` is above one."""
    if values["k1"][0] > 1.0:
        raise ValueError("k1 is too large")
    return 0.0


#: a one-compartment model with a first-order absorption from the depot
#: `PODOSE`: for a dose D at 0, C(t) = D ka / (V (ka - ke)) (exp(-ke t) - exp(-ka t))
PK_MODEL = """
model onecomp
  compartment V = 10
  species C in V = 0
  ka = 1; ke = {ke}
  PODOSE = 0
  PODOSE' = -ka*PODOSE
  absorption: -> C; ka*PODOSE
  elimination: C -> ; ke*C*V
end
"""


#: a parameter of the PK model with `blowup=True` which grows as `B' = kb B^2`
#: and goes to infinity at the time `1 / kb`: the integration up to 48 hours
#: fails for `kb = 1` and works for `kb = 0`, which leaves the model unchanged
PK_BLOWUP = """
  kb = 0; B = 1
  B' = kb*B^2
end
"""


#: the amount of the PK model with `urine=True` which its elimination
#: collects, a cumulative amount which a change empties at the end of a
#: collection interval, and the amount eliminated, which increases
PK_URINE = """
  Aurine = 0
  Aurine' = ke*C*V
  Aelim = 0
  Aelim' = ke*C*V
end
"""


def sbml_pk(ke: float = 0.2, blowup: bool = False, urine: bool = False) -> str:
    """Get the one-compartment model in hours, mg and litres."""
    import libsbml

    text = PK_MODEL.format(ke=ke)
    if blowup:
        text = text.removesuffix("end\n") + PK_BLOWUP
    if urine:
        text = text.removesuffix("end\n") + PK_URINE
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml(text))
    model: libsbml.Model = doc.getModel()
    for uid, kind, scale, multiplier, exponent in (
        ("hr", libsbml.UNIT_KIND_SECOND, 0, 3600.0, 1),
        ("mg", libsbml.UNIT_KIND_GRAM, -3, 1.0, 1),
        ("per_hr", libsbml.UNIT_KIND_SECOND, 0, 3600.0, -1),
    ):
        definition = model.createUnitDefinition()
        definition.setId(uid)
        unit = definition.createUnit()
        unit.setKind(kind)
        unit.setScale(scale)
        unit.setMultiplier(multiplier)
        unit.setExponent(exponent)
    model.setTimeUnits("hr")
    model.setSubstanceUnits("mg")
    model.setExtentUnits("mg")
    model.setVolumeUnits("litre")
    model.getCompartment("V").setUnits("litre")
    model.getSpecies("C").setSubstanceUnits("mg")
    for pid, uid in (("ka", "per_hr"), ("ke", "per_hr"), ("PODOSE", "mg")):
        model.getParameter(pid).setUnits(uid)
    if urine:
        model.getParameter("Aurine").setUnits("mg")
        model.getParameter("Aelim").setUnits("mg")
    return libsbml.writeSBMLToString(doc)


def doubled_c(time: np.ndarray, values: dict[str, Any]) -> np.ndarray:
    """A custom timecourse: twice the concentration `c`."""
    return 2.0 * values["c"]


def clearance_of(covariates: dict[str, Any]) -> dict[str, Any]:
    """A population function: k1 scales with the body weight to the power 0.75."""
    bw = np.asarray(
        getattr(covariates["BW"], "magnitude", covariates["BW"]), dtype=float
    )
    return {"k1": 0.8 * (bw / 70.0) ** 0.75}


def no_mapping(covariates: dict[str, Any]) -> Any:
    """A wrong population function, which returns a list."""
    return [1.0]


def wrong_length(covariates: dict[str, Any]) -> dict[str, Any]:
    """A wrong population function, which returns one value too many."""
    return {"k1": np.ones(len(covariates["BW"]) + 1)}


def covariate_as_target(covariates: dict[str, Any]) -> dict[str, Any]:
    """A wrong population function, which returns a covariate."""
    return {"BW": covariates["BW"]}


def roadrunner_model(model: SBMLModel) -> RoadrunnerSBMLModel:
    """Get a model which a simulator of roadrunner loaded as a model of roadrunner."""
    assert isinstance(model, RoadrunnerSBMLModel)
    return model


def roadrunner_simulator(**kwargs: Any) -> Simulator:
    """Get a simulator of roadrunner, whatever the default engine is.

    sbmlsim-core is the default engine of the package (`DEFAULT_ENGINE`),
    so a test of what roadrunner itself does - its instance `r`, its pool of
    workers, its tolerance vector, the regeneration of its model, the numbers
    it computes bitwise - names roadrunner through this instead of relying on
    the default (#607).
    """
    return Simulator(engine=Engine.ROADRUNNER, **kwargs)


#: a model with an algebraic rule, which sbmlsim-core simulates with IDA
#: since sbmlsim-core 0.10.0 and roadrunner does not load: a rate rule
#: integrates `x` from 1 at the rate 1 and `y - x = 0` determines `y`, so
#: `x(t) = 1 + t` and `y(t) = x(t)` is the solution to compare against
ALGEBRAIC = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="algebraic">
    <listOfParameters>
      <parameter id="x" value="1" constant="false"/>
      <parameter id="y" value="2" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="x">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math>
      </rateRule>
      <algebraicRule>
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><minus/><ci>y</ci><ci>x</ci></apply>
        </math>
      </algebraicRule>
    </listOfRules>
  </model>
</sbml>
"""


#: a fraction whose reference is close to its upper bound, the parameters of a
#: physiologically based model which state a domain: `f_renal` lies in `[0, 1]`
#: and a relative step of 15% would leave it (sbmlsim#592), `stage` is a class
#: of `[0, 3]` and `k` states no domain
FRACTION = """
model fraction
  compartment C = 1
  species A in C = 1
  f_renal = 0.94
  stage = 2
  k = 0.5
  J1: A -> ; k*f_renal*A
end
"""


def with_domains(sbml_text: str, domains: dict[str, Any]) -> str:
    """Get the SBML with the domains of `sbmlsim.domains` on its parameters.

    Args:
        sbml_text: the SBML of the model.
        domains: the domain of a parameter, compartment or species, by its id.

    Returns:
        The SBML, with a distrib uncertainty named `domain` of one `range` span
        on every such element, as the factory of a model writes it.
    """
    import libsbml

    from sbmlsim.domains import DOMAIN, VALUE_SET_URL

    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml_text)
    doc.enablePackage(libsbml.DistribExtension.getXmlnsL3V1V1(), "distrib", True)
    doc.setPackageRequired("distrib", True)
    model: libsbml.Model = doc.getModel()
    for sid, domain in domains.items():
        sbase: libsbml.SBase = model.getElementBySId(sid)
        uncertainty: libsbml.Uncertainty = sbase.getPlugin(
            "distrib"
        ).createUncertainty()
        uncertainty.setName(DOMAIN)
        span: libsbml.UncertSpan = uncertainty.createUncertSpan()
        span.setType(libsbml.DISTRIB_UNCERTTYPE_RANGE)
        span.setValueLower(float(domain.lower))
        span.setValueUpper(float(domain.upper))
        url = VALUE_SET_URL.get(domain.values)
        if url is not None:
            child: libsbml.UncertParameter = uncertainty.createUncertParameter()
            child.setType(libsbml.DISTRIB_UNCERTTYPE_EXTERNALPARAMETER)
            child.setDefinitionURL(url)
            child.setValue(1.0)
    return libsbml.writeSBMLToString(doc)
