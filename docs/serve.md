# Interactive panels

A model declares its interactive surface in its own SBML: the knobs a reader turns, the curves which are drawn, the study data under them and the simulation they run. `python -m sbmlsim.serve` serves that declaration over HTTP and runs its simulations on warm models, so that a reader of a paper, a student in a lecture or a reviewer of a model moves a knob (an impairment class, a dose, a perfusion temperature) and sees the model answer.

The three parts are separate on purpose:

- **the declaration** travels with the model, as an annotation of its `<model>` element (`sbmlsim.panel`, `sbmlsim.panel_sbml`), so a panel is part of the SBML and of the COMBINE archive of a release and not of a checkout;
- **the service** is the python side (`sbmlsim.serve`, the extra `web`): a registry of models, the declarations as JSON and the simulations behind them;
- **the renderer** is javascript of a repository of its own, [sbmlsim-web](https://github.com/matthiaskoenig/sbmlsim-web), the web components `<sbmlsim-panel>` and `<sbmlsim-app>`, which draw a panel from the declaration alone; its README says how to embed them in a page of documentation, a slide or a course.

They meet at three versioned JSON contracts, the payload contract `panel/2`, `paneldata/1` and `app/1`, and at nothing else: see [The contracts](#the-contracts).

## The declaration in the SBML

The panels of a model are an `<annotation>` of its `<model>` element, in the namespace `https://sbmlsim.org/ns/panel/2`. The namespace of the annotation and the wire contract of the payload of a panel are two version lines of their own, which happen to share the number 2: the annotation namespace `ns/panel/2` and the payload contract `panel/2` (see [The contracts](#the-contracts)).

```xml
<model id="hctz" name="hydrochlorothiazide" timeUnits="min">
  <annotation>
    <panels xmlns="https://sbmlsim.org/ns/panel/2">
      <panel id="renal_plasma" title="Plasma concentration over the renal function" subtitle="hydrochlorothiazide after a single oral dose" yLabel="plasma concentration">
        <simulation variant="hctz_body" end="1440" points="200" xUnit="hr">
          <preinit target="BW" value="75"/>
        </simulation>
        <knob id="dose" label="dose" target="PODOSE_hctz" unit="mg" kind="choice" default="25">
          <option label="5 mg" value="5"/>
          <option label="12.5 mg" value="12.5"/>
          <option label="25 mg" value="25"/>
          <option label="50 mg" value="50"/>
        </knob>
        <knob id="egfr" label="renal function" target="f_renal_function" unit="dimensionless" kind="choice" default="1.0">
          <option label="impaired" value="0.4"/>
          <option label="mildly impaired" value="0.7"/>
          <option label="normal" value="1.0"/>
        </knob>
        <curve id="[Cve_hctz]" label="plasma" unit="uM" scale="linear"/>
        <curve id="[Cki_plasma_hctz]" label="kidney" unit="uM"/>
      </panel>
      <panel id="renal_urine" title="Urinary excretion over the renal function" subtitle="hydrochlorothiazide after a single oral dose" yLabel="amount excreted">
        <simulation variant="hctz_body" end="1440" points="200" xUnit="hr">
          <preinit target="BW" value="75"/>
        </simulation>
        <knob id="dose" label="dose" target="PODOSE_hctz" unit="mg" kind="choice" default="25">
          <option label="5 mg" value="5"/>
          <option label="12.5 mg" value="12.5"/>
          <option label="25 mg" value="25"/>
          <option label="50 mg" value="50"/>
        </knob>
        <knob id="egfr" label="renal function" target="f_renal_function" unit="dimensionless" kind="choice" default="1.0">
          <option label="impaired" value="0.4"/>
          <option label="mildly impaired" value="0.7"/>
          <option label="normal" value="1.0"/>
        </knob>
        <curve id="Aurine_hctz" label="urine" unit="umol"/>
        <data id="beermann1976_urine" label="Beermann 1976 (5 mg, oral)" curve="Aurine_hctz" dataset="Beermann1976_Tab1A" x="time" y="value" conversion="1/(297.7 g/mole)">
          <select column="label" value="amount_urine_hctz5po_4"/>
          <at knob="egfr" value="1.0"/>
          <at knob="dose" value="5"/>
        </data>
      </panel>
      <panel id="dose_plasma" title="Plasma concentration over the dose" yLabel="plasma concentration">
        <simulation variant="hctz_body" end="1440" points="200" xUnit="hr">
          <preinit target="BW" value="75"/>
        </simulation>
        <knob id="dose" label="dose" target="PODOSE_hctz" unit="mg" kind="range" min="12.5" max="50" steps="4" default="25"/>
        <curve id="[Cve_hctz]" label="plasma" unit="uM"/>
      </panel>
      <panel id="patient_plasma" title="Plasma concentration of a patient" yLabel="plasma concentration" yMin="0" yMax="2" xMax="24">
        <simulation end="1440" points="50" xUnit="hr">
          <preinit target="PODOSE_hctz" value="0"/>
          <preinit target="BW" value="75"/>
          <derived target="f_renal_function" formula="min(crcl / 110, 1)"/>
        </simulation>
        <knob id="crcl" label="creatinine clearance" unit="ml/min" kind="range" min="10" max="150" steps="8" default="110">
          <option label="normal" value="110"/>
          <option label="mild impairment" value="75"/>
          <option label="moderate impairment" value="45"/>
          <option label="severe impairment" value="20"/>
          <option label="kidney failure" value="10"/>
        </knob>
        <knob id="dose" label="dose" target="PODOSE_hctz" unit="mg" kind="choice" default="25">
          <option label="5 mg" value="5"/>
          <option label="12.5 mg" value="12.5"/>
          <option label="25 mg" value="25"/>
          <option label="50 mg" value="50"/>
        </knob>
        <curve id="[Cve_hctz]" label="plasma" unit="uM"/>
        <curve id="[Cki_plasma_hctz]" label="kidney" unit="uM"/>
      </panel>
    </panels>
  </annotation>
</model>
```

A model declares as many `<panel>` elements as it has panels, each with one `<simulation>`, its knobs, its curves and the study data under them. Every attribute is the field of the declaration it carries, with the camel case exceptions `xLabel`, `yLabel`, `yMin`, `yMax`, `xMax` and `xUnit` of the fields `x_label`, `y_label`, `y_min`, `y_max`, `x_max` and `x_unit`; an attribute which is not set means the default of its field, and a required text which is not set is a panel which cannot be read; the writer leaves out a text which is empty, which is read back as the default of its field, while a hand-written empty text is read as the empty text it is.

`<panel>`:

| attribute | what it is |
| --- | --- |
| `id` | the id a request names, required |
| `title` | the title of the panel, required |
| `subtitle` | the question the panel answers, empty without; it names no value a knob of the panel moves, which the knob shows and follows itself |
| `xLabel` | the label of the time axis, `time` without; a renderer appends the unit the x axis is delivered in (`xUnit`), so the unit is no part of it |
| `yLabel` | the label of the value axis, e.g. `plasma concentration`, empty without; a renderer names that axis after the curves then, and appends the unit they share in either case, so the unit is no part of it |
| `yMin`, `yMax` | the limits of the value axis, in the unit the curves of the panel are delivered in, which they then share; none without, which a renderer fits to the curves. `yMin` is below `yMax`, and both are positive on a panel whose curves declare the `log` scale |
| `xMax` | the end of the time axis, in the unit it is delivered in (`xUnit`, the time unit of the model without), greater than 0 and at most the end of the simulation; the end without |
| `pk` | `True` on a panel which states the pharmacokinetic parameters of its curves in a table under the figure, no attribute without. A renderer reads them off the curves of the state the knobs are at - the peak and the time of it, the area under the curve over the window by the linear trapezoid, and the half-life of the log-linear fit of the terminal phase - so the table is a non-compartmental analysis of what is drawn and moves with the knobs. It is a statement about the curves of the panel: a panel of concentrations declares it, one of an amount in the urine or of a pressure does not, and a curve which no analysis describes (one which stays at zero, one which does not decay) leaves no row and no half-life |

The limits fix the axes, so two settings of the knobs are compared on one scale instead of an axis which follows each curve; the page `patient` of the example fixes them at the highest curve its knobs reach, rounded up, and its time axis at the day it simulates, `xMax="24"` hours of `end="1440"` minutes.

`<band>`, a reference band of the value axis, e.g. the therapeutic range of a drug (`Panel.bands`, `PanelBand`, at most `MAX_BANDS` (4) per panel, sbmlsim 0.66):

| attribute | what it is |
| --- | --- |
| `low`, `high` | the range of the band, finite numbers, `low` below `high`, in the unit the curves of the panel are delivered in, which they then share, as `yMin` and `yMax`, and within a declared `yMin` and `yMax`; both positive on a panel whose curves declare the `log` scale, required |
| `label` | the label of the band, e.g. `Therapeutic range`, required |

`<band low="5" high="15" label="Therapeutic range"/>` is a child of its `<panel>`. A renderer shades the band across the plot at its range, beneath the curves and the study data and above the grid, with its label inside the band, keeps every band within the frame of the value axis and draws it in no legend. A band of curves of different units is refused when the service starts, as limits of such curves are, and a band of a panel without curves or outside a declared limit of the value axis where the panel is declared, since a renderer could not keep it in a frame the limits fix. The plasma panel of the page `dose` of the example declares one, an illustration of one.

`<simulation>`, the one simulation every point of a panel runs:

| attribute | what it is |
| --- | --- |
| `variant` | the variant of the model (`Project.variants`), its default variant without |
| `end` | the end of the simulation, in the time unit of the model, required, greater than 0 and at most `1000000` (`MAX_END`) |
| `points` | the output steps, `200` without, from 2 to `2000`; a run answers the `points + 1` times from 0 to `end`, which the integrator integrates to, so a curve is the solution at its times and not interpolated between the steps of the integrator |
| `xUnit` | the unit the time axis is delivered in, the time unit of the model without |
| `timeShift` | the time added to the time of the result, in the time unit of the model, `0` without (`PanelSimulation.time_shift`, `Simulation.time_shift`): `end`, `points` and the times of the changes stay in the time of the simulation and only the delivered x moves, the sum in the time unit of the model first and then the conversion into `xUnit` |
| `seed` | the seed of the draws of distrib in the initial assignments of the model, an integer in `[0, 2^64)`, which a panel of a model with draws needs, none without (`PanelSimulation.seed`, see [Draws of distrib](simulation.md#draws-of-distrib)): a run is a scan of the seed, whose point `i` of the grid or of the patients of a population draws from `child_seed(seed, i)` of sbmlsim-core, the point 0 from the seed itself, and the draws of a band are a scan of their own over the grid and the draws, whose draw `d` of the point `g` draws from `child_seed(seed, g * draws + d)`, so a request draws the same values in every run; the draws of a point follow its position in the run, not its knobs, so a state alone draws other values than the same state in a grid, and a draw of a band other values than its curve. A panel of a model with draws without a seed is answered with a 422 that names the draws and the seed, and has no static bundle either; the run of a panel of a seed carries it into its bundle, whose page draws as the service does (see [The static bundle](#the-static-bundle)). It is neither the seed of the `uncertainty` nor the one of a population, which draw the parameters and the patients |

Its `<steadyState absoluteTolerance="1e-12" relativeTolerance="1e-10" maxTime="1e14"/>` child is the steady state every point starts from (`PanelSimulation.steady_state`, `PanelSteadyState`, the defaults `1e-8`, `1e-6` and `1e8` of an attribute left out): the model is pre-initialized with the pre-initialization of the point, the values of its knobs and its derived targets included, and integrated to the steady state of that condition, from which the simulation starts at its start, so a knob of the condition, e.g. the renal function, equilibrates again by construction; the steady state is a field of the one request of every point and never a state carried between requests, and a condition which reaches no steady state is a failed point, `NaN` and in `failed`, never an error. Its `<preinit target="BW" value="75"/>` children are the values of the pre-initialization which are no knob, e.g. a body weight; a knob writes its target over them. Its `<derived target="f_renal_function" formula="min(crcl / 110, 1)"/>` children are its derived targets, see [Derived targets](#derived-targets), its `<dosing target="PODOSE_hctz" dose="dose" interval="interval" duration="days"/>` children its dosing protocols, see [Dosing protocols](#dosing-protocols), and its `<uncertainty draws="16" maxDraws="64" level="0.9" seed="0"/>` child the band of the uncertainty of the parameters of the model, see [The band of the parameters](#the-band-of-the-parameters).

`<knob>`, an entity of the model a reader sets, or an input of the formulas of its derived targets:

| attribute | what it is |
| --- | --- |
| `id` | the key of its value in a request and the id of its axis in a grid, required |
| `label` | the knob as it is shown, required |
| `target` | the entity of the model it sets, a selection of the simulation; none for a knob which sets no entity itself and is an input of the formulas of the derived targets, which one of them reads |
| `unit` | the unit of its values, the unit of its target without |
| `kind` | `range` (the default) or `choice` |
| `min`, `max` | the bounds of a range knob, both required for one, `min` below `max` |
| `steps` | the points a grid over a range knob runs, `5` without, from 2 to `64` |
| `default` | the value the knob starts at, required; inside the bounds of a range knob and one of the choices of a choice knob |
| `icon` | the icon a renderer draws left of its label, which says what the knob changes: one of `KNOB_ICONS`, `liver`, `kidney`, `heart`, `blood-flow`, `scalpel`, `body-weight`, `age`, `sex`, `pill`, `clock`, `food`, `drug-interaction`, `gene`, `temperature`, `pump` and `oxygen`; none without, and a declaration refuses any other name and lists them |

The icon is presentational, the same for a knob of a panel, a map panel, a live figure and a population panel (`Knob.icon`): sbmlsim-web (0.13.0 and newer) draws one drawing per name in the colour of the label, as an image named by its name which takes no focus, and nothing for a knob without one, so a renderer which ignores it draws the same curves; the payload of a knob without an icon leaves the key out. The demos name them, e.g. the dose of `examples/panels/hctz.py` `pill`, its creatinine clearance `kidney` and the perfusate flow of `examples/panels/lobule.py` `pump`.

A choice knob has its choices as `<option label="25 mg" value="25"/>` children, in their order. A grid over a choice knob runs its choices, so a choice knob has at most `MAX_GRID` (64) of them, which the declaration checks. A range knob may have them as well, as its named stops: labelled points of its range, each inside its bounds, which a renderer offers as a select of stops above the slider, e.g. the categories of a renal impairment on a slider of the creatinine clearance. The stops are no grid and no kind of their own: the grid of a range knob is its `steps` whatever its stops are, and its `default` need not be a stop.

`<curve>`, one output over the time:

| attribute | what it is |
| --- | --- |
| `id` | a selection of the model, e.g. `[Cve_hctz]`, and the key of its values in a result, required |
| `label` | its entry in the legend, required |
| `unit` | the unit of its values, the unit the model gives the selection without, see [Units](#units) |
| `scale` | `linear` (the default) or `log`, the scale the value axis opens on; the curves of a panel share that axis and declare one scale, a panel whose curves declare two is refused |

The curves of a panel share one axis, so a panel draws one quantity: a concentration of 0.45 and an amount of 47 on one axis is the concentration drawn flat on zero. A model which shows both declares two panels, which the example does with `renal_plasma`, the concentration in the venous plasma and in the plasma of the kidney in `uM`, and `renal_urine`, the amount excreted in `umol`. The label of a curve is then the site alone, since the title of the panel carries the substance.

`<data>`, the measured points drawn under a curve:

| attribute | what it is |
| --- | --- |
| `id` | the key of its values in a result, required; the ids of the series of a panel are distinct |
| `label` | the series as it is shown, e.g. the study it comes from, required |
| `curve` | the curve it belongs under, whose unit it is delivered in; its own `id` without |
| `dataset` | the id of a figure or a table of a study, e.g. `Beermann1976_Tab1A`, required; it is no path |
| `x`, `y` | the columns of the times and of the values, required |
| `yerr` | the column of the error of the values, none without |
| `conversion` | a quantity the values and their error are multiplied by, e.g. `1/(297.7 g/mole)` for the mass of a study which the model carries as a substance |
| `unit` | the unit the series is delivered in, the unit of its curve without, see [Units](#units) |

Its `<select column="label" value="amount_urine_hctz5po_4"/>` children are the rows of the dataset the series is, by the value of every column which selects them, compared with the text of the values of the column; a series without one is every row of its dataset. `<select column="individual" missing="true"/>` selects the rows whose column has no value (`NaN`, `None` or `pandas.NA`, in a column of any dtype), e.g. the rows of the mean of a group among the rows of its subjects, which is `None` in `PanelData.sel` and `null` in the payload; the text `nan` is no missing value.

Its `<at knob="dose" value="50"/>` children are the state of the knobs the series was measured under, by the value every one of them takes: a renderer draws the series only while the figure is at that state, so a panel never shows data of one condition under a curve of another, and a knob the children do not name is not constrained. The state which decides it is the one the drawn answer was run at and not the one the controls are in, since a control moves at once and the figure which answers it a round trip later: a series appears with the curve of its condition and never a moment before it. A knob of such a child is a knob of the panel of the kind `choice` and its value is one of its choices, or a range knob with named stops and its value is one of its stops, because a condition is one of a set of conditions and not a point of a continuum; a panel which conditions on a continuous input declares that knob as a choice knob or gives the range knob stops, and a range knob without stops is refused. The page `patient` of the example draws Beermann 1976 at the stop `normal` of its creatinine clearance, `<at knob="crcl" value="110"/>`. A series without such a child is drawn whatever the knobs are set to, which is right for data of a condition the panel does not vary. The example above shows both halves of that rule: the panel which draws Beermann 1976 declares the dose and the renal function as choices and names the state its series was measured at, the healthy volunteer who took 5 mg, while the panel of the dose alone, which draws no study data, varies the dose as the continuum of a range knob.

The `dataset` is an id and never a path: a separator, a dot and a drive are refused where a panel is read, so a declaration cannot name a file outside of the data of the project of its model.

`sbmlsim.panel_sbml` is that annotation: `panels_from_sbml(sbml)` reads it and `write_panels(sbml_in, sbml_out, panels)` writes it into a model without changing anything else of it, each the inverse of the other for every field. A panel which cannot be read is reported as a `PanelProblem` of its id with its reason and never raised, so one malformed panel never takes a model down: `Project.panels_of(variant)` logs it and reads the others. The reader is strict: an element or an attribute of the namespace which the annotation does not have, e.g. `timeshift` for `timeShift` or a child `<legend>`, is a problem of its panel which names it, never a field left at its default, so a typo never gives a panel another simulation; an element of another namespace is left alone. The namespace is the version of what its elements mean, a version line of its own beside the payload contract: the annotation namespace `ns/panel/2` (sbmlsim 0.64) added `<steadyState>`, `timeShift` and `missing="true"`, which a reader of `ns/panel/1` would have ignored and drawn other curves without an error, and sbmlsim 0.66 added the `<band>` children of a panel within `ns/panel/2`, which an sbmlsim of before reports as a problem of their panel. An annotation of `https://sbmlsim.org/ns/panel/1` is therefore refused as a problem of every panel it declares, which says to run the factory of the model again, and `write_panels` replaces it; an sbmlsim of before 0.64 finds no panels in an annotation of `ns/panel/2`.

A model whose SBML we do not own is covered by `Project.panels`, a mapping of panel id to panel in the project of the model package: the panels of the annotation are read first and the ones of the project are laid over them by id. Both together are what the service serves.

The declaration of a panel in a variant is the one of the SBML of that variant: each build of a model carries its own annotation, so a female build whose reference GFR differs from the male one declares its own stops of a renal impairment and its own study data, and nothing of a panel names a variant. `Project.panels` is the override of every variant and `Project.variant_panels`, a mapping of a variant to its panels, the override of one, laid over `Project.panels` for that variant, which is what a checkout whose SBML of a variant carries no annotation needs. `Project.panels_of(variant)` is the result: the annotated panels of the variant, then `panels`, then `variant_panels[variant]`, reading every SBML once. A model of a male and a female build of other reference creatinine clearances, each build its own SBML file, declares the page of a patient otherwise in its female build:

```py
FEMALE_PLASMA = PATIENT_PLASMA.model_copy(
    update={
        "title": "Plasma concentration of a patient (female)",
        "simulation": PATIENT_PLASMA.simulation.model_copy(
            update={"derived": {"f_renal_function": "min(crcl / 95, 1)"}}
        ),
    }
)

PROJECT = Project(
    name="drug",
    root=Path(__file__).parent,
    variants={
        "male": Path("models/drug_male.xml"),
        "female": Path("models/drug_female.xml"),
    },
    panels={"patient_plasma": PATIENT_PLASMA},
    variant_panels={"female": {"patient_plasma": FEMALE_PLASMA}},
    app=App(
        title="A drug",
        pages=(AppPage(id="patient", title="Patient", panels=("patient_plasma",)),),
        variants=(
            AppVariant(id="male", label="male"),
            AppVariant(id="female", label="female"),
        ),
    ),
)
```

The end to end tests of the renderer serve such a project of the HCTZ model, `examples.panels.hctz_variants:PROJECT_VARIANTS`, whose second variant is a copy of the one SBML file of the example, a device of the demo and of its tests, since a project gives every variant a file of its own.

The `panels` element holds map panels (`<map>`) and live figures (`<figure>`) next to the panels, of one namespace of ids; a simulation from another start than 0 carries `start`, and its timed changes are `<change>` children:

```xml
<map id="lobule" title="Oxygen and ATP along the lobule" time="120.0">
  <simulation end="120.0" points="120"/>
  <knob id="flow" label="perfusate flow" target="Q" unit="ml/min" kind="range" min="0.25" max="2.0" steps="8" default="1.0"/>
  <geometry>
    <polygon id="z1">
      <ring points="1.0,0.0 0.5,0.866 -0.5,0.866 -1.0,0.0 -0.5,-0.866 0.5,-0.866"/>
      <ring points="0.956,0.0 0.478,0.828 -0.478,0.828 -0.956,0.0 -0.478,-0.828 0.478,-0.828"/>
    </polygon>
    <outline points="1.0,0.0 0.5,0.866 -0.5,0.866 -1.0,0.0 -0.5,-0.866 0.5,-0.866"/>
    <mark x="0.0" y="0.0" label="central vein"/>
  </geometry>
  <readout id="atp" label="ATP" unit="mM" targets="[ATP_z1]">
    <scale name="magma" low="0.0" high="2.0" start="0.0" end="1.0"/>
  </readout>
  <zoneCurve id="{target}" label="{readout}, {zone}" unit="mM" scale="linear"/>
</map>
<figure id="flow_figure" title="Flow and oxygen" experiment="LobuleFlow" figure="flow" points="240">
  <knob id="o2_in" label="inflow oxygen" target="O2_in" unit="mM" kind="range" min="0.05" max="0.4" steps="8" default="0.2"/>
</figure>
```

The points of a ring are `x,y` pairs separated by spaces and the targets of a readout are separated by spaces, the stops of a scale are `<stop position="0.0" color="#000000"/>` children, and a `<change time="60.0" target="vmax" value="2.4e-05"/>` of a `<simulation>` is a `PanelChange`, a change of a formula carries `formula` in place of `value` and the state of the knobs it belongs to as `<at knob="medium" value="1.0"/>` children, and a curve, a `zoneCurve` and a `readout` of a linear conversion carry it as a `<conversion factor="-50.0" offset="100.0" unit="mmol/l"/>` child. A `<figure>` is the reference to a figure of an experiment of the project, see [Live figures](#live-figures); the live figure itself is derived where it is served.

### Derived targets

A knob sets one entity of the model, while an entity of a model is often a formula of the inputs a reader knows: the renal function of a model from a creatinine clearance, the activity of an enzyme from the activities of its two alleles. `<derived target="..." formula="..."/>` children of the `<simulation>` (`PanelSimulation.derived`) declare them: an entity of the model (an SBML `SId`) and a formula of the math of PEtab over the ids of the knobs of the panel and numbers, e.g. `min(crcl / 110, 1)` or `(a1 + a2) / 2 / 100`. A knob without a `target` is an input of such formulas alone.

- **The units are the formula's.** A formula sees the value of each knob as the number the knob carries, in the unit the knob declares and without a conversion, and its result is the value of the target in the unit of the model: `min(crcl / 110, 1)` reads a clearance in `ml/min` and gives the dimensionless renal function, so a formula states its conversion itself.
- **A derived target is set by its formula alone**: it is no target of a knob of the panel and no key of its `preinit`, which the declaration refuses.
- **The service compiles the formulas and a renderer never evaluates one.** When it starts, the service checks the formulas of every panel of every variant of a model, whether an app shows it or not: a formula which is no math, one which reads a symbol which is no knob of its panel and a knob without a target which no formula reads are refused with a message which names the model, the variant, the panel and the target or the knob, e.g. `The formula 'min(clearance / 110, 1)' of the derived target 'f_renal_function' of the panel 'patient_plasma' of the model 'hctz' in its variant 'default' reads ['clearance'], which are no knobs of the panel; ...`.
- **A target is an entity of the model.** When it starts, the service checks that the target of every knob, every derived target and every key of a `preinit` is a parameter, a species, a compartment or a species reference of an id of the model of each variant, or `[S]`, the concentration of a species `S`, read with libsbml from the SBML it reads for the panels anyway; a typo is refused with a message which names the model, the variant, the panel and the id, e.g. `The panel 'patient_plasma' of the model 'hctz' in its variant 'default' sets 'f_renal_fucntion', a derived target, which is no entity of the model: ...`, and not answered with a 500 on every request. A hierarchical model, whose entities are the ones of its flattened model, is not checked.
- **A derived target is no entity of a rule.** When it starts, the service checks that no derived target is the variable of an assignment rule or an entity an algebraic rule determines (`sbmlsim.panel_sbml.rule_variables`, `Project.model_rules`), whose value a value before the initialization is not, e.g. `The derived target 'C' of the panel 'bolus' of the model 'rate' in its variant 'rate_toy' is set by an assignment rule of the model, ...`. The variable of a rate rule is a derived target, e.g. the bolus `IVDOSE_icg` of an injection derived from the body weight, `0.5 * bw`: its initial value is the start of its integration. A hierarchical model is not checked, and the engine refuses such a target on a request.
- **A run evaluates them with numpy.** A formula which reads a knob of the grid is a value of the dimension of the grid, evaluated at its points at once, and one which reads no knob of the grid is one value of the pre-initialization. The knobs of a grid are one dimension of the points of their product in C order, so a formula of two knobs of the grid has its value at every point, and the rows of the answer are in the C order of the knobs as they are without one.

### Dosing protocols

A dosing protocol (`PanelDosing` of `PanelSimulation.dosing`) repeats a dose: the knob `dose` sets the first dose on its target at the start, as every knob does, and the same dose is added to the target again every `interval` (a knob without a target, a time in its unit, `hr` or `day`; 0 is a single dose) while the doses are before the `duration` (a knob of a time, optional, the end of the simulation without) and the end, e.g. once or twice daily for a week. The model is not changed: the doses are changes of the simulation at their times which add the dose to the target in the state before them, `PODOSE_hctz + 25`, so a protocol works for every route a model doses (`PODOSE_<s>`, `IVDOSE_<s>`, ...), and a grid over the dose, the interval or the duration runs a simulation per point with its own doses.

```py
from sbmlsim.panel import Choice, Knob, PanelDosing, PanelSimulation

INTERVAL = Knob(
    id="interval",
    label="dosing",
    unit="hr",
    kind="choice",
    default=24.0,
    choices=(
        Choice(label="single dose", value=0.0),
        Choice(label="once daily", value=24.0),
        Choice(label="twice daily", value=12.0),
    ),
)
DAYS = Knob(id="days", label="days", unit="day", min=1.0, max=7.0, steps=7, default=3.0)
SIMULATION = PanelSimulation(
    end=7 * 24 * 60.0,
    dosing=(
        PanelDosing(
            target="PODOSE_hctz", dose="dose", interval="interval", duration="days"
        ),
    ),
)
```

### Changes and protocols

A simulation changes entities at times (`PanelSimulation.changes`, `PanelChange`), in the units of the model, e.g. the medium of a machine perfusion changed at 3 h. A change sets a number or the value of a formula (`PanelChange.formula`) of the math of PEtab over the selections of the model (`S` the amount of a species, `[S]` its concentration, a parameter, a compartment), the knobs of the panel, `time` and numbers, with the semantics of the changes of an experiment (PEtab v2): every value of one time is evaluated with the state just before the change, and then all of them are set at once. A formula sees a knob as the number it carries in its declared unit, as a derived target does, and gives the value of the target in the unit of the model. The medium change of a reservoir is the formula of the experiments of pkpdsim, `(1 - f)*[X_res] + f*X_fresh` per perfusate species.

A change may belong to a state of the knobs (`PanelChange.at`), which makes a choice knob a protocol of changes: the simulation of a state runs the changes without `at` and the ones whose `at` it is at, so a reader picks a protocol as any value of a knob, a scenario sets it with the other knobs of its condition and a page scans it as any knob ([Scans of a page](#scans-of-a-page)), the protocols side by side. A knob of a protocol has no target; the `at` of a change is a choice of a choice knob or a named stop of a range knob of the panel, as the state of a series of the study data, and two changes of one target at one time belong to different values of a knob.

```py
from sbmlsim.panel import Choice, Knob, PanelChange, PanelSimulation

MEDIUM = Knob(
    id="medium",
    label="medium change",
    kind="choice",
    choices=(
        Choice(label="none", value=0.0),
        Choice(label="at 60 min", value=1.0),
        Choice(label="at 40 and 80 min", value=2.0),
    ),
    default=0.0,
)
FRACTION = Knob(
    id="fraction", label="replaced fraction", min=0.25, max=1.0, default=0.5
)
PROTOCOLS = {0.0: (), 1.0: (60.0,), 2.0: (40.0, 80.0)}
SIMULATION = PanelSimulation(
    end=120.0,
    points=120,
    changes=tuple(
        PanelChange(
            time=time,
            target=f"[O2_z{k}]",
            formula=f"(1 - fraction)*[O2_z{k}] + fraction*O2_in",
            at={"medium": choice},
        )
        for choice, times in PROTOCOLS.items()
        for time in times
        for k in range(1, 21)
    ),
)
```

The output of a panel of changes is its times exactly, a time of a change after the start two rows, the state before the change and after it, and the times of the changes of every state are rows of every state: a state without a change at such a time outputs that row twice, so every state of a panel shares the `x` of its rows and the protocols of a scan are drawn over one axis. When it starts, the service compiles the formula of every change and refuses one which is no math, a symbol which is neither a knob of the panel nor an entity of the model and a symbol which is both, and a knob without a target is accepted when a formula of a change reads it or a change belongs to a state of it. A run folds a formula as the experiments fold it (sbmlsim-core's planner simulates to the change and evaluates the formula with that state), so a protocol of a panel is the simulation of the experiment with the same changes, to the bit (`tests/serve/test_protocols.py`). `examples.panels.protocols:PROJECT` is the demo, the protocols of medium changes of the toy lobule.

A web app of the model and an exported bundle run a formula of a change in the page, which evaluates a linear form only (see [The static bundle](#the-static-bundle)): a sum of a constant and of selections times constants, in the order the engine sums them, e.g. the medium change, where a constant is any part of the formula which reads no selection, the knobs, numbers and `time` with every operation of the math, and a formula may be a `piecewise` whose conditions read the knobs alone and whose values are such sums (sbmlsim 0.66). The service refuses a formula of another shape when it starts, with a message which names the model, the variant, the panel, the change and why, so a panel the service runs is one its web app and its bundle run as well.

A loading dose is such a `piecewise`: a regimen which starts with a dose of a knob of its own and goes on with the maintenance dose of the knob of the dose changes the first dose and adds the further doses (pkdb_models #627):

```py
from sbmlsim.panel import Choice, Knob, PanelChange

LOADING = Knob(
    id="loading",
    label="loading dose",
    unit="mg",
    kind="choice",
    choices=(
        Choice(label="none", value=0.0),
        Choice(label="6 mg", value=6.0),
        Choice(label="15 mg", value=15.0),
    ),
    default=0.0,
)
CHANGES = (
    # the first dose: the loading dose where there is one, else the dose of
    # the knob `dose`, whose target is PODOSE_rap
    PanelChange(
        time=0.0,
        target="PODOSE_rap",
        formula="piecewise(loading, loading > 0, PODOSE_rap)",
    ),
    *(
        PanelChange(time=k * 1440.0, target="PODOSE_rap", formula="PODOSE_rap + dose")
        for k in range(1, 14)
    ),
)
```

### The limits

| limit | value | what it bounds |
| --- | --- | --- |
| `end` | 1000000.0 | the end of the simulation of a panel, in the time unit of its model |
| `points` | 2000 | the output steps of that simulation, whose run answers one time more |
| `knobs` | 16 | the knobs of a panel, which are the axes one request may grid over; the work of a request is bounded by `grid` and `points`, and a knob which is not gridded is one value of the pre-initialization |
| `grid` | 64 | the points of one axis, and the product of the axes of one request |
| `curves` | 16 | the curves of a panel |

They are the bounds of the declaration and of a request alike, so a request over them is refused where it is read, before a model is loaded, and the declaration of a panel carries them under `limits`: a renderer reads the limits of the endpoint it talks to instead of carrying its own.

## Units

A unit a panel declares is a promise its model has to keep, and this is the one rule behind it. A panel which does not follow it declares a unit its model cannot deliver, which is a failure of every request of that panel and not of the one declaration.

- **The unit of a curve is the unit it declares, else the unit the model gives that selection.** `<curve id="[Cve_hctz]" unit="uM"/>` is delivered in `uM`; `<curve id="Aurine_hctz"/>` is delivered in the unit the model carries `Aurine_hctz` in.
- **A result names a unit in the short form of pint**: a unit the model gives is named as the axes of the static figures of sbmlsim name it, a concentration the model carries in `mmole/liter` is named `mmol/l` and a unit id of the model by its expression. A unit a curve, a readout of a map, an `x_unit` or a series declares is named as it is declared, in that short form and in the order of the declaration, whether or not the values of the model are converted into it: a curve declared in `uM` is named `μM`, an `x_unit` of `hr` is named `h`, a curve declared in `mM` of a model whose concentration is `mmol/l` is named `mM`, also when `mM` is a unit id of the model, and one declared in `μmol/min/g` is named `μmol/min/g` and not `μmol/g/min`; a unit pint has no symbol of keeps its declaration, `%`, and a unit id of the model alone, e.g. `mmole_per_l`, is named by its expression. A figure of an experiment keeps no declaration, so it may name a declared unit otherwise, e.g. `mg/kg/min` for a panel's `mg/min/kg`. Within one panel, and within the readouts and the curves of the zones of one map, one unit is one text: every curve, readout and series whose unit is a unit the panel declares takes the text of its first declaration, in the order of the curves and then of the series, so a curve declared `mM` and a curve of the same unit which declares none are both `mM`, and so are curves declared `mM` and `mmol/l`, which a renderer then draws on one axis or under one colour bar. A dimensionless unit, whose short form is empty, keeps its text.
- **A declared unit which the values of the model cannot convert to is refused**, where the units of a panel are resolved and therefore alike on a run and on the study data: `<curve id="Cve_hctz" unit="uM"/>` on a model which carries `Cve_hctz` as an amount raises `The unit 'uM' of the curve 'Cve_hctz' is no unit of its values, which the model gives in 'mmol'.`, which the service logs with its traceback and answers with its fixed 500. The concentration of that species is the selection `[Cve_hctz]`, which is `mmol/litre` and converts.
- **The delivered unit is identical on `simulate` and on the study data**, unless a series declares a unit of its own. The `units` of a simulation and the `unit` of a series of `paneldata/1` of the same panel are the same text for one axis, and so are `units["x"]` and the `x_unit` of a series, so the points of a study and the curve above them share a scale.
- **"No unit" is `null` on both contracts.** A curve whose selection the model gives no unit, and a model whose time has no unit, deliver their values as they are; a dataset under them must carry no unit either.
- **A unit may be a unit id of the model**, e.g. `mmole_per_l`, because every unit of a panel is resolved in the unit registry of its model, the only registry which knows these ids.
- **The x** is the `xUnit` of the simulation, else the time unit of the model; `end` and `points` stay in the time unit of the model whatever `xUnit` is, so `end="1440"` of a model of minutes is one day delivered on an axis of hours.
- **A knob** takes its values in the unit it declares, else in the unit of its target; the values of a request and the `values` of an axis of a result are in that unit, which the result names.
- **A knob of a temperature** may declare a unit with an offset, `°C` or `°F`, which a reader reads and sets, and sbmlsim converts its value as the target holds the temperature (`sbmlsim.serve.runner.knob_conversion`, #792). SBML has no unit with an offset but the unit kind celsius of level 2 version 1, the temperature on the Celsius scale (`degC`), which every unit of a temperature converts into, 37 °C and 310.15 K are 37. Otherwise a model holds a temperature either as an absolute temperature, a kelvin, where 37 °C is 310.15, or as the number of its degrees on a scale in a step of that scale, a unit definition of the kind kelvin whose id names the scale, `delta_degC` as pint names the step (or `degC` itself), where 37 °C is 37 and 98.6 °F is 37 as well: the number of the model is the reading on its scale, e.g. the temperature `T` of a machine perfusion, whose formulas compute the absolute temperature as `T + 273.15`. A pairing whose meaning is ambiguous is refused when the service starts, naming the panel, the model and the variant: a unit id of a scale whose definition is no step of that scale (a `degF` defined as a kelvin), a knob in `K` of a target which holds a reading (a kelvin of pint is a temperature and a step alike: declare `°C` for a reading or `Δ°C` for a step), a target which is no temperature and the dose of a dosing protocol, which is added to its target. A knob of a live figure converts alike, which the derivation of the figure checks against the value of its target in the experiment.
- **The limits of the value axis** (`yMin`, `yMax`) are in the unit the curves of the panel are delivered in, so the curves of a panel with such a limit are delivered in one unit, compared as a unit and not as a text (`uM` and `umol/l` are one); a panel whose curves are of different units and which declares one is refused where its units are resolved, alike on a run and on the study data, e.g. `The limits of the value axis of the panel 'renal_plasma' are in the unit its curves are delivered in, which they do not share: the curve '[Cve_hctz]' in 'μM', the curve '[Cki_plasma_hctz]' in 'nM'.`. **The end of the time axis** (`xMax`) is in the unit of the x and lies within the simulation, whose `end` is converted from the time unit of the model into it; one beyond it is refused there as well.
- **A series of the study data** which declares a `unit` of its own is delivered in it as it is and is not checked against its curve, so a series may be drawn on a scale of its own; `conversion` is applied to the values and their error before. A series whose `id` is no curve of the panel is delivered in the unit of its own dataset.

## Map panels

A map panel (`sbmlsim.panel.MapPanel`, the contract `mappanel/1`) colours the polygons of a geometry by the readouts of a run over time, e.g. the 20 zones of a liver lobule from periportal to pericentral coloured by their oxygen and their ATP. It shows one map per readout side by side, all of one geometry, and one time slider which they share: at a time of the slider, the polygon `k` of a readout takes the colour of the value of its target `targets[k]` at that time. A reader sets the knobs, which run the simulation as the knobs of a panel do, and plays the time.

- **the geometry** (`MapGeometry`): the rings of every polygon (a ring inside another one is a hole, the even-odd rule of the renderer), the id of every polygon, at most `MAX_POLYGONS`, the rings of an `outline` drawn as lines over the map and `marks`, points with a label, e.g. the portal triads and the central vein;
- **the readouts** (`MapReadout`), at most `MAX_READOUTS`: an id, a label, the unit it is coloured in and one selection of the model per polygon, in the order of the ids of the geometry, which is checked when the map is declared; its `scale` (`ColorScaleSpec`) is the `ColorScale` of the spec `figure/1` of sbmlsim-core (a `name` of a colour map of the renderer, `COLOR_SCALES` of the bindings of sbmlsim-core in lower case, e.g. `blues` and not `Blues`, checked when the scale is declared, or `stops`, `low`, `high`, `center`, `log`, `gamma`, `start`, `end`), and a readout without one is coloured with `viridis` from the smallest to the largest value of the readout over the zones and the times of the run, which a renderer takes from the run it draws; a readout of a `conversion` (`LinearConversion(factor, offset, unit)`) delivers `factor * value + offset` of the value of its target in `unit` (the unit of the model without), in the `unit` of the readout as it declares it, e.g. the living fraction of a zone as the percent of dead cells, `LinearConversion(factor=-100, offset=100)` of the unit `%`, so its scale, its colour bar and the curves of a zone of its targets are in the converted unit (a curve of a panel takes a `conversion` alike, `PanelCurve.conversion`);
- **the curves of a zone** (`curves_of_zone`): templates of curves whose id contains `{target}`, which a click on a polygon fills in for every readout with the target of that readout in the clicked zone (`MapPanel.zone_curves`, plain replacement, which a renderer does alike; `{readout}` and `{zone}` of a label are the label of the readout and the id of the zone), so a click shows the time courses of that zone out of the run the map holds already; a template which declares neither a unit nor a conversion and fills in the target of a readout is the curve of that readout, of its conversion;
- `time`, the time the maps show first in the unit of the x, the end of the simulation without.

A map runs as the panel of every selection it reads (`MapPanel.run_panel`): the targets of its readouts and the curves of every zone, at most `MAX_MAP_CURVES`, with its knobs and its simulation. The service, its cache and the recipe of a bundle therefore run a map as the panel it is, and a map runs one state of its knobs or a grid of them, a row per point as a panel answers it (since sbmlsim 0.62, the values of a scan of its page in one request), and no draws. The static figures of the same geometry are drawn with the polygons of the renderer of sbmlsim-core in the scale of their readout, `plot.polygons(rings, values, ids=ids, **scale.arguments())` of `sbmlsim.plot`, so the figure of a report and the map of a page are one drawing.

```py
MapPanel(
    id="lobule",
    title="Oxygen and ATP along the lobule",
    geometry=lobule_geometry(),
    readouts=(
        MapReadout(
            id="o2",
            label="oxygen",
            unit="mM",
            targets=tuple(f"[O2_z{k}]" for k in range(1, 21)),
        ),
        MapReadout(
            id="atp",
            label="ATP",
            unit="mM",
            targets=tuple(f"[ATP_z{k}]" for k in range(1, 21)),
            scale=ColorScaleSpec(name="magma", low=0.0, high=2.0),
        ),
    ),
    knobs=(FLOW, O2_IN),
    simulation=PanelSimulation(end=120.0, points=120),
    curves_of_zone=(PanelCurve(id="{target}", label="{readout}, {zone}", unit="mM"),),
)
```

`examples.panels.lobule:PROJECT` is the demo: a toy lobule of 20 zones (`examples.panels.lobule_model`) with this map, a panel of three zones beside it, the drawing of a perfusion whose regions open knobs and a live figure.

## Live figures

A live figure (`sbmlsim.panel.LiveFigure`, the contract `livefigure/2`) is a figure of a simulation experiment whose curves a renderer simulates: the spec `figure/1` of its static figure, as the renderer of sbmlsim-core draws it, with every curve which a simulation draws bound to that simulation (`LiveBinding`: the element, the key of its simulation, its x, the time or a formula, its y, a formula of the selections of the model, and the unit of its axis). A renderer runs the simulations at the values of the knobs, writes the curves of the run into the `x` and the `y` of the bound elements and draws the very spec again, so the static figure and its live version are one drawing by one renderer. The study data and every element which is not bound stay as they are drawn.

`sbmlsim.live.live_figures(experiment, knobs=...)` derives the live figures of an experiment which ran from its figures, through the figure model itself (`sbmlsim.plot.resolve.figure_elements`, which `figure_chart` is), so the spec of a live figure is the spec of its static figure element for element. A curve of task data whose x is the time and whose y is a selection of the model is bound to the simulation of its point: the simulation of its task at the point of the scan its line draws (a curve over the points of a scan draws one line per point, and `Data(sel=...)` selects the point of the other dimensions). A simulation is the plan of its point, compiled by sbmlsim-core against the model of the task, in the units of the model: its start and end, its pre-initialization (the changes of the model included) and its changes at their times (`PanelSimulation.start`, `PanelSimulation.changes`, `PanelChange`), on the variant whose SBML is the source of the model of the task. A curve of a function of task data and a curve over another x than the time are bindings of formulas (see below). Every other element of task data cannot be derived and raises a `ContractError` which names the element and why: bars, a band or an area of task data, a curve of an observable, a curve of errors (a live figure draws no error bars of a run yet: a page fills the `x` and the `y` of an element, so `LiveBinding.yerr` is no part of a derived figure), a function of a reduction, of the time or of selected rows, a point of a dimension of models, a steady state with a pre-initialization of its own (a pre-equilibration condition of PEtab, named by its targets) or after the end of the simulation, and a value of a formula before its initialization. The variant of a simulation is the one `SimulationExperiment.variant_of` names, else the variant whose SBML is the source of the model of the task, and a variant the hook names must be that file: a hook which names another one (e.g. the sex of a body model for a task of another model) is a `ContractError` naming the element, the file of the model and the variant, since the figure would run on another model than its experiment. A change of a formula of a simulation, e.g. the medium change of a reservoir, is a change of that formula (`PanelChange.formula`), which the service folds as the experiment does, so a live figure of medium changes is its static figure at the defaults of its knobs, bitwise.

A simulation with a steady state before its start (`Simulation(presimulation=SteadyState(...))`, e.g. an experiment of a PBPK model which equilibrates the body before its doses) is derived with it: its criterion becomes the `steady_state` of its simulation (`PanelSteadyState`: the absolute and the relative tolerance and the horizon), so every run of the live figure equilibrates in the condition of its knobs again, in the service and in a page alike, and a knob of the condition (renal function, heart failure, body weight) is correct by construction. Its time shift (`Simulation.time_shift`, e.g. `-1440` minutes of a day of run in) becomes the `time_shift` of its simulation, which moves the delivered time only. The bound of the end of a simulation, `MAX_END`, is `1e6` in the time unit of the model (1.9 years of a model in minutes), since the end is declared by a model and never by a request; the work of a request stays bounded by the output times, the points, the simulations of a figure and the steps of the integrator.

A curve of one point per simulation is a binding of `points`: a line which spans one dimension of values of the scan of its task (it does not draw a line per point of that dimension, `over`, and the other dimensions are selected or single), whose x is a coordinate of that dimension (`dim.target`, the formula of the selection `target`) or a formula of the selections, and whose y is a selection or a `Formula` observable all of whose reductions are `at(e, t)` of one number `t`, e.g. the sodium in the urine at the end of a scan over the renal function. The binding names the simulation of every point in their order (`LiveBinding.points`, the keys `task[flat]`, each equilibrated in its own condition) and the time every point is read at (`LiveBinding.at`, with the shift, in the time unit of the model), and its point `k` is its x and its y evaluated on the one row of the simulation `points[k]` whose time is `at`, of two rows of that time the last, the state after a change, as `at` reads it; a point whose run failed or has no row of that time is `null`. A page reads the row by the equality of two doubles which the service and the page compute alike, so a simulation of a point delivers its x in the time unit of the model, and `t` must be a row of every simulation: its end, the time of a change after its start or a time of its output `times`, with the shift; an `at` between rows, the reductions `max`, `min` and `mean`, a PK parameter, an observable of other observables and a curve of points at two times are refused naming the element, since a page does not interpolate. The derivation runs the scan of the points again with the selections the binding reads and compares the served values with the static figure to the bit, as for every binding.

The `x`, the `y` and the `yerr` of a binding (`LiveBinding`) are formulas of the math of PEtab over the selections of its simulation, evaluated on the result of the run time by time; a binding reads no knob, a selection of the id of a knob is the selection; a selection alone is the formula of its values, and a curve of a function of task data (`Data(function=..., variables=...)`) is the binding of its formula, its variables replaced by their selections and its parameters by their numbers, e.g. `BILE_RATE / M_liver` or `1 - alive` on an axis in %. A run of a live figure keeps the selections its bindings read (`LiveBinding.reads`) in the units of the model, and a formula is evaluated on their numbers and converted by the factor from the unit pint gives its operations into the unit of its axis (`sbmlsim.live.binding_formula`, `evaluate_binding`). The names of a function are replaced in one pass (`rate / M` of the variable `rate`, the selection `M`, and the number `M = 2.5` is `(M) / (2.5)`), and the derivation evaluates the formula the binding serves, compiled as the service compiles it, on the selections of the results of the experiment times its factor, and compares that with the curve of the static figure, which evaluates the function on quantities, element by element and to the bit, refusing a formula whose units pint converts inside an operation; a function of a reduction (`max(x)`), of the time or of selected rows is refused as well. The `x` is the time of the simulation or a formula of no time, e.g. one selection over another. In a page, the arithmetic `+ - * /` and the negation of a formula are the ones of the service to the bit; the power `^` and a function of numpy (`exp`, `log10`, ...) are the ones of the math library of the browser, each call within 4 units in the last place of its value of numpy (`FUNCTION_ULPS` of sbmlsim-core), whose own functions depend on the CPU (its SIMD kernels), and a formula carries that difference through its arithmetic, by more where it cancels (e.g. `1 - exp(x)` near 0). The power has the values of numpy where `**` of JavaScript differs: `1 ^ NaN` and `NaN ^ 0` are 1 and `(-1) ^ ±inf` is 1.

A simulation of a live figure runs as a panel (`LiveFigure.run_panel`): its curves are the selections its bindings read, in the units of their axes, and it outputs what the simulation of the experiment outputs, the steps of the integrator (`output="steps"`) or its times (`output="times"`, `PanelSimulation.times`), with two rows at a change after the start, so the live figure at the defaults of its knobs draws the curves of the static figure, bitwise on one engine (`tests/serve/test_maps.py` checks it on the demo and on the eleven doses of Weir 1998 of the HCTZ model). A simulation of a live figure draws the draws of distrib of its model from the seed of its point of the experiment (`PanelSimulation.seed`): the seed of the simulation of its task, and for the point `i` of a scan `child_seed(seed, i)` of the seed of the scan, so the live figure of a model with draws draws what its static figure draws, and a task of such a model without a seed is a `ContractError` naming the element and the draws. A grid of output times is an opt-in (`ExperimentFigure.points`, `live_figures(points=...)`), whose output adds the times of the changes with their two rows. Every knob of the figure sets its target in every simulation before its initialization, so at its default it must reproduce the experiment, which the derivation checks: a knob whose target a simulation sets at a change, a knob whose target the bound simulations set to different values (e.g. the dimension of a scan the figure draws one line each of, which the knob would collapse into one) and a knob whose default, in the units of the model, is not the value of its target in the simulations are refused with a `ContractError` which names the figure, the element and the knob. The value of a knob in the units of the model is the number the service and a page set, `value * factor + offset` (`knob_conversion`), so a knob of a temperature in °C sets 310.15 for 37 °C of a target in kelvin and 37 of a target which holds a reading on the Celsius scale, in a live figure as in a panel (see [Units](#units)).

The spec of a live figure carries no curve of a run: the `x` and the `y` of every bound element are empty arrays, which a page fills from its own runs, while the study data and every unbound element are drawn as the static figure draws them, so neither the service nor a bundle nor the web app ships a precomputed curve, and the web app of a model does not depend on what its simulations compute.

A model declares a live figure by reference to its experiment, `ExperimentFigure`: the id a page names, a title and a subtitle, the name of the class of the experiment among the experiments of the project, the key of its figure, its knobs and the opt-in grid of its simulations. The live figure itself is derived from a run of that experiment in its project (`sbmlsim.live.derive_live_figures`, every experiment run once for all its figures), when the service registers the model, so a figure which cannot be derived refuses the startup with a message which names it, and a request never runs an experiment; a registry built otherwise derives them on the first request, inside the admission of its model.

```py
ExperimentFigure(
    id="flow_figure",
    title="Flow and oxygen",
    experiment="LobuleFlow",
    figure="flow",
    knobs=(O2_IN,),
)
```

## Population panels

A population panel (`sbmlsim.panel.PopulationPanel`, the contract `populationpanel/1`) asks how a population of virtual patients answers a knob: it draws `n` patients from distributions which may read its knobs, simulates every patient at every value of the scan of one of its range knobs and summarizes every run by its scalars, which it shows as a box per value of the scan, beside the histograms of the drawn quantities. A page names it as it names a panel, a map panel or a live figure (one namespace of part ids), and the web element `<sbmlsim-population>` of sbmlsim-web draws it. The demo is the toy clearance of a dye by the liver, `examples.panels.population:PROJECT`:

```bash
python -m sbmlsim.serve --model population=examples.panels.population:PROJECT --open
```

```py
from sbmlsim.panel import (
    DrawHistogram,
    Knob,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PopulationPanel,
    ScalarBoxPlot,
)
from sbmlsim.population import LogNormal, Lookup, Measured, MultivariateNormal

# TIMES (the output times) and LIVER_TABLES (an MvnTable per class of the age)
# as in examples/panels/population.py
RISK = PopulationPanel(
    id="risk",
    title="Retention of the dye after a resection",
    knobs=(
        Knob(
            id="bw",
            label="body weight",
            target="BW",
            unit="kg",
            min=30.0,
            max=140.0,
            default=75.0,
        ),
        Knob(id="age", label="age", min=18.0, max=84.0, default=50.0),
        Knob(
            id="liver_volume",
            label="liver volume",
            unit="ml",
            min=500.0,
            max=3000.0,
            default=1500.0,
            optional=True,
        ),
        Knob(
            id="resection",
            label="resection",
            target="resection_rate",
            min=0.1,
            max=0.9,
            default=0.5,
        ),
    ),
    simulation=PanelSimulation(end=15.0, output="times", times=TIMES),
    population=PanelPopulation(
        n=16,
        seed=36,
        draws=(
            LogNormal(name="FUPTAKE", s=0.25, scale=1.0),
            LogNormal(name="PVKG", s=0.1, scale=40.0),
            MultivariateNormal(
                names=("LIVVOLKG", "LIVBFKG"),
                by=Lookup(knob="age", edges=(50.0,), tables=LIVER_TABLES),
            ),
        ),
        measured=(Measured(name="LIVVOLKG", value="liver_volume / bw", cv=0.05),),
        targets={
            "f_uptake": "FUPTAKE",
            "FVli": "LIVVOLKG/1000",
            "f_bloodflow": "LIVBFKG/(COBW*60*FQh)",
            "plasma": "PVKG*bw/1000",
        },
    ),
    scan=PanelScanAxis(knob="resection", values=(0.1, 0.5, 0.9)),
    scalars=(
        PanelScalar(
            id="R15", formula="at(C, 15) / loglinear_intercept(C, 2, 15)", label="R15"
        ),
        PanelScalar(id="pdr", formula="-loglinear_slope(C, 2, 15)", label="PDR"),
        PanelScalar(id="p", formula="1/(1 + exp(-4*(R15 - 0.3)))", label="risk"),
        PanelScalar(id="cmax", formula="max(C)", unit="ng/ml", label="peak"),
    ),
    plots=(
        ScalarBoxPlot(scalar="R15", y_label="retention after 15 min"),
        ScalarBoxPlot(scalar="p", y_label="risk of an outcome", y_min=0.0, y_max=1.0),
        DrawHistogram(draw="FUPTAKE", x_label="uptake factor"),
        DrawHistogram(draw="LIVVOLKG", x_label="liver volume [ml/kg]"),
        DrawHistogram(draw="LIVBFKG", x_label="hepatic blood flow [ml/min/kg]"),
    ),
)
```

The parts of the declaration:

- `knobs`: the knobs of the panel, as the knobs of a panel; a knob without a target is read by a formula of the population or of a scalar, or by the lookup of a multivariate normal. A population panel owns its knobs: no scenario, scan or region of a page sets them, and a page shows no control of them above its grid.
- `Knob(optional=True)`: a quantity a reader may not know, e.g. a liver volume which was not measured. It sets no target, only a population panel declares one (a panel, a map panel and a live figure refuse it), and a formula reads its value, its `default` while it is unknown, and a formula of a target or a scalar its flag `known_<id>`, 1 for a known value and 0 else. A dump of a knob which is not optional leaves the field out, so the other contracts are as they were.
- `simulation`: the simulation of every patient, of the explicit output `times`, which every patient shares and the reductions of the scalars read, without a dosing protocol, an uncertainty or a steady state; its `preinit`, its derived targets and its changes apply as in a panel.
- `population` (`PanelPopulation`): `n` patients, at most `MAX_DRAWS`, the `seed` of their scores, the `draws`, the `measured` quantities and the `targets`, a target of the model (an `SId`) to a formula over the knobs, the flags, the draws, numbers and the constant parameters and constant compartments of the model which no rule sets, e.g. `"f_bloodflow": "LIVBFKG/(COBW*60*FQh)"`. A target of the population is set by its formula alone: no knob, `preinit` or derived target sets it as well.
- `scan` (`PanelScanAxis`): a range knob of the panel which is not optional and at most `MAX_SCAN_VALUES` distinct values inside its bounds, the x of the box plots. The patients are the same at every value of the scan, so no draw reads the knob of the scan: neither a parameter of its distribution, nor the lookup of a multivariate normal, nor the measured value of a quantity, which the declaration refuses naming the panel, the draw and the knob; a target of the population may read it.
- `scalars` (`PanelScalar`): at most `MAX_SCALARS` values per patient in their order, each a formula of the math of PEtab over the knobs, the flags, the draws, the earlier scalars and the reductions of the curves of the run of the patient (`sbmlsim.simulator.formula.scalar_tree`): `at(x, t)` the value at the last output row of the time `t`, the state after a change, `t` an output time; `max(x)` and `min(x)` over the output rows, ignoring `NaN`; `loglinear_intercept(x, t0, t1)` and `loglinear_slope(x, t0, t1)`, the least squares line of `log(x)` over the rows of `t0 <= time <= t1` whose values are positive and finite, `NaN` with fewer than 3 of them. A reduction does not nest, and a selection is read only inside a reduction. `unit` is the unit the scalar is delivered in, which its derived unit must convert to (`sbmlsim.simulator.observables.derive_unit`, public now), the derived unit without; `label` the scalar as it is shown.
- `plots`: `ScalarBoxPlot(scalar, y_label, y_min, y_max)`, a box per value of the scan, the box of `sbmlsim.sensitivity.plots.box_stats` (the median, the quartiles, the whiskers at 1.5 times the interquartile range and the outliers beyond them), and `DrawHistogram(draw, bins, x_label)`, the histogram of a draw over the patients, `bins` of equal width over the range of the drawn values (`sbmlsim.sensitivity.plots.histogram`), 20 by default (`DEFAULT_BINS`) and at most `MAX_BINS`. A panel author declares readable labels, since an axis without one shows the id of the scalar or the name of the draw, and the limits of a box plot whose labels are wider than five characters, so the room of its tick labels holds from the first frame.

The annotation of the SBML holds a population panel as `<population>` next to `<panel>`, `<map>` and `<figure>` (`ModelPanels.populations`), with the children `knob`, `simulation`, `sample` (of `normal`, `lognormal`, `multivariateNormal` of `table`, `measured` and `target`), `scan`, `scalar`, `boxPlot` and `histogram`, and the project overrides them by `Project.populations` (`populations_of`).

### Distributions and the conditional normal

The distributions are the objects of `sbmlsim.population` (pydantic and the standard library, so a declaration loads no numpy and no bindings), every parameter a finite number or a formula of the knobs and numbers (no flag, draw or symbol of the model, which the compiler refuses):

- `Normal(name, mean, sd)`, `mean + sd*z`;
- `LogNormal(name, s, scale)`, `scale*exp(s*z)`, the convention of scipy;
- `MultivariateNormal(names, by=Lookup(knob, edges, tables))` or `MultivariateNormal(names, table=MvnTable(mean, covariance))`: a joint normal of at most `MAX_POPULATION_COORDINATES` named coordinates whose mean vector and covariance matrix (`MvnTable`) a class of a knob chooses, `edges` the upper bounds of the classes, closed on the right (`knob <= edge` in order, the last table the otherwise), compiled as `mean_c + L_c z` with `L_c` the Cholesky factor of the covariance of the class;
- `Measured(name, value, cv)`: the coordinate `name` of a draw is known with an error when the optional knob its `value` reads is known, `value*(1 + cv*z)`, e.g. `liver_volume / bw`.

The other coordinates of a multivariate normal with a measured one are drawn from the conditional normal given the measured coordinates, `mu_u + B (x_m - mu_m) + L_cond z_u` with `B = S_um S_mm^-1` and `L_cond` the Cholesky factor of `S_uu - B S_mu`, compiled per subset of measured coordinates (at most 8) and per class and selected by `piecewise` on the flags of the knobs. A measured value is written out as its expression of knobs and scores, so no draw reads another. This is the one change against a population which sets a measured coordinate and draws the others from their marginals: the coordinates keep their correlation with the one a reader knows.

`sbmlsim.population.compiler.compile_population` writes every drawn quantity as a formula of the math of PEtab over the knobs, the flags and independent standard normal scores `score_<k>`, every number the double of its text, so whoever evaluates the formulas needs the scores and no sampler.

### The scores and the population SBML

The population draws `k` independent standard normal scores per patient, one per univariate draw, one per coordinate of a multivariate normal in the order of its names, then one per `Measured` in its order. The scores are the design `random` of `design/1` of sbmlsim-core with `k` standard normal marginals and the `seed` of the population (`sbmlsim.serve.population.population_scores`), so every reader on every platform has the same patients.

The service and the bundle simulate the patients on one SBML, the population SBML of the panel (`sbmlsim.serve.population.population_sbml`): the SBML of the variant with a constant parameter per score (`panel_score__<k>`), per knob a formula reads (`panel_knob__<id>`), per flag of an optional knob (`panel_known__<id>`) and per draw (`panel_draw__<name>`), and an initial assignment of every draw, every target of the population and every derived target to its formula, written as MathML from the parse tree of the formula. Its model key is `<variant>-<12 hex digits>` of its sha256, its warm model is the one of that key, and a patient is that model with its scores, the numbers of its knobs and its flags set before the initialization, so the engine computes the draws and the targets. The draw of a patient is the first row of the curve `panel_draw__<name>` of its run, so a histogram reads the values the engine computed.

### The routes and the contracts

The service answers `GET /api/models/{model}/populations/{population}[?variant=V]` with the declaration `populationpanel/1` and `POST /api/models/{model}/populations/{population}/simulate` with `{values, scan, variant}` with the answer `populationresult/1` of one value of the scan, so a page sends one request per value and draws every box as its answer arrives. A request is checked before anything is loaded or read from the cache: a 422 for a knob id the panel does not declare, a value its knob does not take, `null` of a knob which is not optional, a value of the knob of the scan in `values` and a value of the scan which is none of its values. `null` and a left-out optional knob are both unknown, and a knob which is not optional and is left out runs at its `default`. An answer is kept under its `spec_hash` and served again by `GET /api/sim/{spec_hash}`, as the answer of a panel; a population run is admitted as the run of a panel (`MAX_WAITING`), and the service checks every population panel of every variant of the project when it starts (`_check_populations`), on the variant it runs on (the variant a request names, else the one the panel names, else the default variant): the population compiles, its scalars, targets and changes read what the model has (a formula of a change is a linear form a page runs, as for a panel), and its population SBML and the units of its scalars are written, so a population the model cannot run is refused when the service starts and not by its requests. A hierarchical model, whose entities are not read, has the symbols of the formulas of its changes checked by its first run, and a patient which does not integrate is a failed patient of the answer (`status.failed`).

`populationpanel/1` (`sbmlsim.panel.population_payload`, `population_from_payload`):

| field | what it is |
| --- | --- |
| `contract` | `populationpanel/1` |
| `panel` | `{id, title, subtitle}` |
| `axes` | the knobs, each as a knob of `panel/2`, an optional knob with `optional: true` |
| `simulation` | the `PanelSimulation` of every patient |
| `population` | `{n, seed, draws, measured, targets}`, every draw with its `kind` (`normal`, `lognormal`, `multivariate_normal`) |
| `scan` | `{knob, values}` |
| `scalars` | `[{id, formula, unit, label}]`, in their order |
| `plots` | `[{kind: "box", scalar, y_label, y_min, y_max}]` and `[{kind: "histogram", draw, bins, x_label}]` |
| `limits` | `{draws, scalars, scan_values, coordinates, bins, knobs}`, the limits below |

`populationresult/1` (`sbmlsim.serve.payload.PopulationResponse`):

| field | what it is |
| --- | --- |
| `contract` | `populationresult/1` |
| `spec_hash` | the sha256 of the canonical JSON of the resolved request, an optional knob as given |
| `scan` | the value of the knob of the scan |
| `scalars` | per scalar id the value of every patient, in the unit of `units` |
| `draws` | per draw name the drawn value of every patient |
| `units` | per scalar id its unit, `null` for none |
| `provenance` | as the provenance of a panel, its `panel` the id of the population panel and its `model_sha256` the sha256 of the population SBML which ran |
| `status` | `{ok, patients, failed}`: whether every patient integrated, the `n` of the population and the indices of the patients which did not, whose scalars and draws are `null` |

A value which is not finite is `null`: every scalar and draw of a patient in `status.failed`, and a scalar of a patient which integrated whose reduction has no value, e.g. a log-linear window without three positive values, so `null` alone never means that a patient failed. No answer carries a timecourse.

`panelbundle/5` (the static bundle, `sbmlsim.serve.export`) is `panelbundle/4` with `populations` in every answer, empty for a model without one: per population panel its `declaration` (`populationpanel/1`) and its `run`, the recipe of its run panel (the selections its scalars read and the curve `panel_draw__<name>` of every draw, in the units of the model) on the model key of its population SBML, a directory of its own under `models/`, whose absolute tolerances are the ones of the warm population model. The run carries the fields of the run of a panel, its `knobs` with the parameters of the population SBML, and adds:

| field of `run` | what it is |
| --- | --- |
| `known` | per optional knob a formula reads the parameter of its flag, which a reader sets to 1 for a knob a request gives a value and to 0 for an unknown one |
| `scores` | the `parameters` of the scores in their order and their `values`, one row of `k` doubles per patient, the patients of the service |
| `draws` | per draw name the selection of its curve, whose value is its first row |
| `scalars` | per scalar in its order its `id`, its `tree` (`sbmlsim.simulator.formula.scalar_tree`: the nodes of a constant with `["known", id]`, `["draw", name]`, `["scalar", id]`, `["sel", s]` inside `["at", x, t]`, `["max", x]`, `["min", x]`, `["loglinear_intercept", x, t0, t1]` and `["loglinear_slope", x, t0, t1]`), the `factor` from its derived unit to its delivered `unit`, and that `unit` |
| `scan` | the `knob` of the scan and its `values`, one request per value |

A reader evaluates a tree on the rows of the run of every patient, the output times with a time of a change after the start twice, an earlier scalar in its derived unit, and multiplies the result by the factor where it is not 1. `panelbundle/5` is a clean cut: an endpoint of sbmlsim-core 0.65.0 and later reads `panelbundle/5` only and refuses `panelbundle/4`, and an older endpoint refuses `panelbundle/5`.

### The limits of a population

The limits of a population panel, which its declaration carries under `limits`:

| limit | value | what it bounds |
| --- | --- | --- |
| `MAX_DRAWS` | 256 | the patients of a population, `n` |
| `MAX_SCALARS` | 8 | the scalars of a population panel |
| `MAX_SCAN_VALUES` | 16 | the values of the scan |
| `MAX_POPULATION_COORDINATES` | 3 | the coordinates of one multivariate normal (2^3 = 8 subsets of measured coordinates) |
| `MAX_BINS` | 100 | the bins of a histogram of a draw |
| `MAX_KNOBS` | 16 | the knobs of a population panel, which a request may set |

A population panel runs at most `MAX_DRAWS` times `MAX_SCAN_VALUES`, 4096 simulations, 256 per request, and its `seed` is at most `MAX_SEED`, 2^64 - 1, the largest seed of the designs of sbmlsim-core, refused where it is declared.

### Parity of the service and the browser

The service is the oracle of a page. Both simulate the population SBML with the scores of the service on the engine of sbmlsim-core, so the draws, the targets and the integration of every patient are the same by their bits. The scalars after the reductions are bitwise for the arithmetic, the comparisons, the logic, `piecewise`, `at`, `max` and `min`, within 4 units in the last place for the elementary functions and the power (e.g. the `exp` of a risk), which the engine and numpy compute each on their own (`tests/serve/test_population.py`, `FUNCTION_ULPS`), and within the bound of their closed form for the log-linear lines, whose sums cancel and so grow the few units in the last place of the logarithms of JavaScript and numpy by the condition of the line (e.g. `R15`, a ratio of an `at` and a `loglinear_intercept`): an intercept within a relative 1e-12, `|a - b| <= 1e-12 * max(|a|, |b|)`, and a slope within `1e-12 * max(|a|, |b|) + 1e-12 * max(|l|) / (t_last - t_first)`, `l` the logarithms and `t` the times of the rows of its window, the size of the rounding noise of a slope; a scalar which reads an earlier one takes its bound. The box and the histogram of a page are `boxStats` and `histogram` of sbmlsim-core (`summary.mjs`, 0.65.0), the numbers of `box_stats` and `histogram` of `sbmlsim.sensitivity.plots` by their bits, which the web app registers with the renderer.

## The app of a model

The pages above the panels are the declaration of the project of the model (`Project.app`, `sbmlsim.panel.App`) and no part of the SBML, because navigation is no model semantics: an app is a title, a subtitle, its pages, each a list of panel ids with the scenarios a reader picks from, the variants of the model a reader switches between and the citation, the DOI and the licenses of the provenance footer. A model app is therefore configuration and not code of its own.

What the declaration cannot check itself is checked when the service registers its models, before any request: a page which names a panel the model does not declare and a variant the project does not have are refused at startup, with a message which names them. The declaration of a panel may differ by the variant, so the pages are checked in every variant the app is served in: the default variant of the project and every variant the app names. In each of them, every panel of every page is a panel of the variant, the shared knobs below are declared alike and the scenarios set values of their knobs; the app route answers these variants and refuses another one with a 422.

A knob id which more than one panel of a page declares is one knob of that page: the app shows one control for it above the panels and sets every panel which declares it from that control, so every plot of a page is of the state its controls show: a panel whose run failed says that it cannot draw that state rather than draw another one. The panels must therefore declare such an id alike, field for field, and two panels of one page which declare it differently are refused at startup, with a message which names the model, the page, the knob id, the two panels and the fields which differ, e.g. `The page 'renal' of the app of the model 'hctz' in its variant 'default' shows the panels 'renal_plasma' and 'renal_urine', which declare the knob 'dose' differently (default); the panels of a page share a knob they both declare, so they must declare it alike.`. The same id on different pages is two knobs, so the HCTZ app declares `dose` as a choice of tablets on its page `renal` and as a range on its page `dose`.

A page may declare the size of its panels (`AppPage.size`): `regular`, or `small` for a page of many readouts side by side, one small panel per output of the model under the knobs the page shares, which sbmlsim-web lays out several to a row.

A page may declare scenarios (`AppPage.scenarios`, `sbmlsim.panel.Scenario`): named states of its knobs a reader picks from, an id distinct within the page, a label and the values of the knobs it sets, e.g. the example patients of a clinical question or the classes of an impairment. A reader who picks one sets every knob it names at once, and a knob it does not name keeps its value. When it registers its models the service checks that every knob a scenario names is a knob some panel of the page declares, and that its value is a value of that knob in every panel which declares it, inside the bounds of a range knob (a stop or not) and one of the choices of a choice knob, with a message which names the model, the variant, the page, the scenario, the knob and the panel. The shell owns every knob it sets, so a knob a scenario names is one control of the page and in `shared` even when one panel declares it, and the panel shows no control of its own for it. A variant may declare the scenarios of a page of its own (`AppVariant.scenarios`, by the id of the page), which replace the ones the page declares in that variant and are checked against the knobs of that variant alone: the builds of a model offer different stops of a knob, e.g. the renal function of the studies of each build, so a scenario of a study of one build is no state of the other. The app route answers the scenarios of the variant it serves, so a shell reads the scenarios of the build it holds and needs to know nothing of the variants, and every variant of the body carries what it declares, so a shell can show what another build offers without fetching it. The page `patient` of the example has three patients, a healthy one at 25 mg, a moderate impairment at 25 mg and a severe one at 12.5 mg:

```py
AppPage(
    id="patient",
    title="Patient",
    panels=("patient_plasma", "patient_urine"),
    scenarios=(
        Scenario(
            id="healthy", label="healthy, 25 mg", values={"crcl": 110.0, "dose": 25.0}
        ),
        Scenario(
            id="moderate",
            label="moderate impairment, 25 mg",
            values={"crcl": 45.0, "dose": 25.0},
        ),
        Scenario(
            id="severe",
            label="severe impairment, 12.5 mg",
            values={"crcl": 20.0, "dose": 12.5},
        ),
    ),
)
```

Scenarios are of the app and not of the SBML, so they have no annotation.

A page names panels, map panels and live figures alike, by their ids, which they share; the heads of the app name the kind of each (`panel`, `map` or `figure`), so a shell asks for its declaration at its route. An app may name a static figure of its information view (`App.information_figure`), e.g. the overview of the model its factory draws: the path of an SVG file relative to the root of the project and below it, at most `MAX_INFORMATION_FIGURE_BYTES` (1 MiB); the web app of a rebuild (`Project.create_models(out)`) reads a figure in the directory of the factory from the rebuild and any other from the package, as it reads the variants. The declaration carries the path; the service reads the file when it registers the model, refusing a file which is missing, no SVG, too large or a link out of the root with a message which names the path and the model, and the app answers it as a data URL of the SVG, `information_figure` (`data:image/svg+xml;base64,...`, `null` without, sbmlsim 0.64), which a shell shows as an image: an image runs no script and loads nothing, so the drawing of a file needs no sanitizer, which an inline SVG would. The bundle and the web app carry it in the answer of the app. The field is new to `app/1`, which keeps its version: sbmlsim-web, which validates the fields it reads, ignores a field it does not know, and no other field changes its meaning (`app_from_payload` of an older sbmlsim refuses it, as it refuses every field it does not know). The figure of the app (`AppFigure`) may open knobs: a region of the drawing is a control panel when `AppFigure.knobs` names the knob ids a click on it opens, e.g. the flow of the pump of a drawing of a perfusion circuit, and `AppFigure.values` names the knob whose value is printed beside a region. A region is the key path of its part, the `data-k` attributes from the outside in joined by `/`, or the id of an element (`data-element`) of a drawing of the renderer of sbmlsim-core. Every knob of a region is a knob of every page which shows the figure, which the service checks when it registers the model (`App.check_figure_knobs`), and the shell of such a page owns it as it owns the knobs of a scenario: it is in `shared` even when one panel declares it.

### Scans of a page

A page may declare the knobs a reader scans (`AppPage.scan`, `sbmlsim.panel.PageScan`): while a scan is on, every panel of the page which declares its knob draws each of its curves once per value of the scan, coloured by the value on one colour scale of the page, and every other knob stays live, so a change of one runs the scan again. A scan names its knob and its values, which are the ones it declares (`values`), a count of points over the range of a range knob (`points`, as a grid over the knob runs them, `Knob.values`) or, with neither, the stops of the knob: the choices of a choice knob and the named stops of a range knob, in the order the knob declares them. A scan has two values at least and at most `MAX_SCAN_VALUES` (16), a page scans one knob at a time and at most one of its scans is `on`, which opens the page with that scan on; without one, a reader switches a scan on. The HCTZ example scans the stages of the renal function on the page `renal`, four doses over the range of the dose on the page `dose` and the creatinine clearance over its five stops or the dose over its choices on the page `patient`:

```py
AppPage(
    id="patient",
    title="Patient",
    panels=("patient_plasma", "patient_urine"),
    scenarios=PATIENTS,
    scan=(PageScan(knob="crcl"), PageScan(knob="dose")),
)
```

When it registers its models the service checks every scan in every variant the app is served in: its knob is a knob some part of the page declares, its values resolve from the knob (a scan of the stops of a knob without two of them, or of points over a choice knob, is refused), every value is a value of the knob in every part which declares it, and no panel which declares it outputs the steps of the integrator, which run no grid. The message names the model, the variant, the page, the knob and the part. The shell owns a scanned knob as it owns the knobs of a scenario, so it is in `shared` even when one panel declares it, and the app route answers every scan with the values it runs (`pages[].scan`, `{"knob": "dose", "values": [12.5, 25.0, 37.5, 50.0], "on": false}`, `"on": true` for the scan the page opens with), so a shell reads the values and never the rule which gave them. A page without a scan carries an empty `scan`.

A panel runs a scan as one request, a grid of the values of the scan over its knob (`"grid": {"crcl": [110.0, 75.0, 45.0, 20.0, 10.0]}`, see the routes below), so the curves of a value are the ones of a run at that value alone, and the panels of a page which run one simulation share one run of the scan, as they share a run of one state. A map panel runs the scan as one request as well, a grid of the values over the knob of its run panel, and draws its maps as small multiples, one map of every readout per value on one colour scale per readout (sbmlsim-web 0.14), while the curves of its zones draw every value; a live figure, which runs one state, draws one value, which a reader picks. The scan ships in sbmlsim 0.62. A panel draws no band while a scan is on, since a band per value would hide the curves it is around. Scans are of the app and not of the SBML, so they have no annotation.

```py
AppFigure(
    svg=SETUP_SVG,
    title="Perfusion circuit",
    panels={"liver": ("lobule",)},
    knobs={"pump": ("flow",), "oxygenator": ("o2_in",)},
    values={"pump": "flow", "oxygenator": "o2_in"},
)
```

### Explorer pages

A page which shows the figure of its app is an explorer: the drawing, whose regions open knobs, and a card of the controls of every knob the shell of the page owns, beside the drawing where both fit and under it below, one state, so a value set on the drawing or in the card shows on both (`AppPage.controls`, `"both"` by default). `"figure"` keeps the controls of the knobs of the regions on the drawing alone, the card holding the knobs no region opens, and `"knobs"` keeps them in the card alone, the drawing printing the values of its regions and opening no knob; a page without the figure keeps the default, and `controls` other than `"both"` without `figure` is refused. The app answers the field on every page (`pages[].controls`); a reader of `app/1` which predates it ignores it, and sbmlsim-web reads its absence as `"both"`, so `app/1` keeps its version.

Every knob a page scans (`AppPage.scan`) has a scan button beside its control, in the card and on the region which opens it: one press scans the knob, every panel and map of the page which declares it drawing one curve per value, the legend of a panel naming the values with their unit, the slider marking the values in their colours; a second press switches the scan off, and the button of another knob moves the scan, one at a time. A scan of a choice knob runs its choices, all of them or the subset `values` names, so a choice knob without a target which selects a protocol of changes (`PanelChange.at`) draws a curve per protocol. `examples.panels.explorer:PROJECT` is the demo, its page `explorer` the drawing of a perfusion with its reservoir and the panels of `examples.panels.protocols`, a scan of the flow over three values and of the protocol of the medium changes over its choices:

```py
AppPage(
    id="explorer",
    title="Explorer",
    panels=("medium_map", "medium_zones"),
    figure=True,
    shown=("medium_map", "medium_zones"),
    scan=(PageScan(knob="flow", values=(0.5, 1.0, 2.0)), PageScan(knob="medium")),
)
```

The elements of a drawing may follow the knobs (`sbmlsim.panel_drawing`): an element with an `id` names its knob, `data-bind="<knob id>"`, and exactly one effect, which sbmlsim-web applies whenever the knobs of the page change, by setting style properties of the element alone, no script in the drawing:

| attribute | value | effect |
| --- | --- | --- |
| `data-bind-fill`, `data-bind-stroke` | two or three stops `value:colour;value:colour`, ascending, in the declared unit of the knob | the fill or the stroke on the ramp, interpolated in OKLab and clamped to its ends |
| `data-bind-speed` | `value:seconds`, the period of a turn at one value | a rotation whose period is inversely proportional to the value, stopped at 0 and under reduced motion; its centre `data-bind-origin="x y"`, else the centre of the box of the element |
| `data-bind-level` | empty, or `low:high` | the element drawn up to the share of the value in the range of the knob (of a range knob) or in `low:high`, from the bottom of its box |
| `data-bind-opacity` | `low:high` | the opacity from 0 at `low` to 1 at `high`, linear and clamped |
| `data-bind-map`, `data-bind-map-stroke` | `value:colour;value:colour` by the value of a choice | the fill or the stroke of each choice of a choice knob or named stop of a range knob; another value keeps the colour of the drawing |
| `data-bind-show` | values of choices separated by spaces, `1 2` | the element shown at these values (`display: inline`, so an element the drawing hides at the defaults, `display="none"`, is shown) and hidden at any other |

A colour is a colour of CSS (`#rrggbb`, a named colour, `currentColor`, `rgb()`, `hsl()`, `oklch()`, ...), and a ramp or a map may have a variant for a dark scheme of the page, `data-bind-fill-dark`, `data-bind-stroke-dark`, `data-bind-map-dark` and `data-bind-map-stroke-dark`, with the values of its light one. The demo turns the impeller of the pump with the flow, colours the tube to the liver by it, fills the reservoir to the replaced fraction, colours its outline by the protocol and shows the mark of a medium change for a protocol of changes:

```xml
<path id="pump-impeller" d="M132 44 V76 M116 60 H148" data-bind="flow" data-bind-speed="1:2" data-bind-origin="132 60"/>
<path id="tube" d="M154 60 H240" data-bind="flow" data-bind-stroke="0.25:#c6dbef;2:#08519c" data-bind-stroke-dark="0.25:#4a6a8a;2:#9ecae1"/>
<rect id="reservoir-level" x="15" y="36" width="54" height="45" data-bind="fraction" data-bind-level=""/>
<circle id="medium-mark" cx="60" cy="44" r="4" fill="#e6550d" display="none" data-bind="medium" data-bind-show="1 2"/>
```

The drawing is drawn by its author at the defaults of its knobs: that is what it shows as a file, in the documentation and the release of a model, and a page applies the state of the knobs from the first frame it draws; sbmlsim writes nothing into it. The figure refuses an attribute which starts with `data-bind` and is none of `DRAWING_BINDINGS`, a bound element without an id, a binding of no or of two effects and a value which does not parse, naming the element, the attribute and the reason, where it is declared; the service refuses, when it registers the model, a knob which is no knob the shell of every page which shows the figure owns and a value of a map or a show which is no value of a choice of it, naming the element, the knob, the page and the model in its variant; and an information figure which binds an element, an image which follows no knob. A binding to a readout of a simulation, `data-bind="readout:<part id>.<readout id>"`, is reserved and refused as not supported yet.

## The service

`sbmlsim.serve` is a FastAPI application over `Simulator.run`. It needs the extra `web` (fastapi, uvicorn, anyio and httpx2), which `pip install "sbmlsim[web]"` installs and which the package itself does not need: nothing of sbmlsim imports the service, so `import sbmlsim` imports neither fastapi nor uvicorn.

### The command

```bash
python -m sbmlsim.serve --model ID=REFERENCE [--model ID=REFERENCE ...] [--host HOST] [--port PORT] [--static DIR] [--allow-origin ORIGIN ...] [--experiments] [--open] [--timeout SECONDS] [--export DIR]
```

| option | what it does |
| --- | --- |
| `--model ID=REFERENCE` | a model of the service: the id a request names and the project it is served from, `module:attribute` of a `sbmlsim.project.Project`; repeat it per model |
| `--host HOST` | the address the service binds, `127.0.0.1` without |
| `--port PORT` | the port, `8000` without |
| `--static DIR` | a directory served under the API, e.g. the slides or the pages which embed the panels |
| `--allow-origin ORIGIN` | an origin which may talk to the API from another one (CORS); repeat it per origin, none without |
| `--experiments` | serve the routes which run the simulation experiments of a model as jobs, see [The simulation experiments as jobs](#the-simulation-experiments-as-jobs); off without, which is what a public deployment keeps |
| `--open` | open the browser on the service once it is up; off without |
| `--timeout SECONDS` | the wall clock deadline of every simulation of the service, `30` without (or the milliseconds of `SBMLSIM_CORE_TIMEOUT_MS` of the environment), `0` for none: a point which runs longer, e.g. a model or an engine which does not end for a value inside the bounds of a knob, is answered as a failed point (`null`, its index in `failed`, a 200) with the message of the deadline in the log, and its thread is free again. The deadline belongs to the runtime of the engine, one per process, so it is set in the process of the service before its first model is loaded and applies to everything it simulates, the derivation of its live figures at its startup and its jobs included. An answer with a point which may have failed by the deadline is kept in no cache, neither the run its panels share nor the answer of its hash, so the next request of the state runs it again; a failure of the model stays cached. `--export` sets no deadline, since it serves no reader (a `SBMLSIM_CORE_TIMEOUT_MS` of the environment still applies); the library and the run layer keep no deadline, a script or an analysis completes whatever the load of the machine |
| `--export DIR` | serve nothing and write the static bundle of every model into `DIR/<model id>/` instead, see [The static bundle](#the-static-bundle) |

The projects are loaded once, before the server starts, and the registry of the models is what a request reaches: a request names a model id of this command line and a panel id of that model and nothing else, never a module, a project reference or a path. A model is loaded and compiled when a panel of it is first simulated, or when the study data of a panel is first asked for, whose units its model resolves, and stays warm after that.

The address of the service is written on stdout, everything else is logged on stderr. The exit codes are the ones of [`python -m sbmlsim.run`](run.md): 0 when the server stopped or the bundles of `--export` are written, 2 for a bad command line, which argparse writes with its usage, and 4 for a model which is no project, whose app names something a variant of the model does not declare, whose page declares one knob id differently on two panels or has a scenario of a value its knob does not take, or whose formula of a derived target is no math or reads no knob of its panel.

### The teaching mode: one command

A lecture, a talk or a page of the documentation is one command, which serves the pages and the API from one process. A fresh environment installs sbmlsim with the extra `web`, see [Installation](installation.md):

```bash
pip install "sbmlsim[web]"
python -m sbmlsim.serve --model hctz=hctz_model.project:PROJECT --static slides --open
```

The deck is then `http://127.0.0.1:8000/` and the API is under the same origin, so a panel in the page talks to its own origin. That is not a convenience, it is what keeps the panels working in a browser of 2026:

- since Chrome 142 a request from a public `https` page to `http://localhost` is Local Network Access and asks the reader for a permission, which a lecture cannot rely on;
- Safari blocks the same request as mixed content, an `http` endpoint fetched from an `https` page, and never asks;
- a page which is served by the service itself is of the origin of the API, so neither applies and no CORS header is needed at all.

A page which is served from another origin, a deck on GitHub Pages or a course in Moodle, talks to a public `https` endpoint and needs `--allow-origin https://that.origin` for each of them. The service takes no credential: a browser sends no cookie and no authorization header of another origin to it.

### The routes

| route | what it answers |
| --- | --- |
| `GET /healthz` | that the service is up, with its version and the number of its models; it loads no model |
| `GET /api/models` | the models the service serves, in the order of the command line |
| `GET /api/models/{model}/app?variant=` | the app of the model, the contract `app/1`, with the shared knobs and the heads of the panels of a variant; a 404 for a model which declares none |
| `GET /api/models/{model}/panels` | the panels the default variant of the model declares, their ids, titles and subtitles |
| `GET /api/models/{model}/panels/{panel}?variant=` | the declaration of one panel in a variant, the contract `panel/2` |
| `GET /api/models/{model}/panels/{panel}/data?variant=` | the study data behind its curves in a variant, the contract `paneldata/1` |
| `POST /api/models/{model}/panels/{panel}/simulate` | the curves of a run of the panel at the values of its knobs or over a grid of them, with the band of the draws it asks for |
| `GET /api/models/{model}/maps/{map}?variant=` | the declaration of a map panel in a variant, the contract `mappanel/1` |
| `POST /api/models/{model}/maps/{map}/simulate` | the curves of a run of the map at the values of its knobs or over a grid of them (since sbmlsim 0.62), the `SimulateResponse` of the panel of its targets and zones; draws are a 422 |
| `GET /api/models/{model}/figures/{figure}?variant=` | a live figure, the contract `livefigure/2`, derived from a run of its experiment when the service registers the model |
| `POST /api/models/{model}/figures/{figure}/simulate` | the curve of every bound element of a live figure at the values of its knobs (`LiveSimulateResponse`: `elements` by the id of the element, each its `simulation`, `x`, `y`, `x_unit` and `unit`); a grid or draws are a 422 |
| `GET /api/models/{model}/populations/{population}?variant=` | the declaration of a population panel in a variant, the contract `populationpanel/1`, see [Population panels](#population-panels) |
| `POST /api/models/{model}/populations/{population}/simulate` | the scalars and the draws of every patient of a population panel at one value of its scan, the contract `populationresult/1` |
| `GET /api/sim/{spec_hash}` | the stored answer of a simulation by its hash, as immutable |
| `POST /api/models/{model}/experiments` | a 202 with the job of a run of the simulation experiments of the model; with `--experiments` only |
| `GET /api/jobs/{job_id}` | that job as it is now, with the figures of a finished one; with `--experiments` only |
| `GET /api/jobs/{job_id}/figures/{path}` | one file of the directory of a job, e.g. a figure the job lists; with `--experiments` only |
| `GET /docs`, `GET /openapi.json` | the OpenAPI document of the API, which FastAPI renders from the bodies |

`--static DIR` is mounted at `/` after these routes, so it shadows none of them. The query `variant` is optional: without it a route answers the declaration of the default variant, and a variant the model does not have is a 422 which names the model and its variants.

The bodies below are the answers of a service of the hydrochlorothiazide model. The panels are the `renal_plasma` and the `renal_urine` of the annotation above with a shorter simulation (120 min and two output steps), two of their doses and the default variant of the project, so that the arrays fit on this page.

The declaration of a panel is its `panel/2` payload, here the one of `renal_urine`:

```json
{
  "contract": "panel/2",
  "panel": {
    "id": "renal_urine",
    "title": "Urinary excretion over the renal function",
    "subtitle": "hydrochlorothiazide after a single oral dose",
    "x_label": "time",
    "y_label": "amount excreted",
    "y_min": null,
    "y_max": null,
    "x_max": null,
    "pk": false
  },
  "axes": [
    {
      "id": "dose",
      "label": "dose",
      "target": "PODOSE_hctz",
      "unit": "mg",
      "kind": "choice",
      "min": null,
      "max": null,
      "steps": 5,
      "choices": [
        {"label": "5 mg", "value": 5.0},
        {"label": "25 mg", "value": 25.0}
      ],
      "default": 25.0
    },
    {
      "id": "egfr",
      "label": "renal function",
      "target": "f_renal_function",
      "unit": "dimensionless",
      "kind": "choice",
      "min": null,
      "max": null,
      "steps": 5,
      "choices": [
        {"label": "impaired", "value": 0.4},
        {"label": "mildly impaired", "value": 0.7},
        {"label": "normal", "value": 1.0}
      ],
      "default": 1.0
    }
  ],
  "curves": [
    {"id": "Aurine_hctz", "label": "urine", "unit": "umol", "scale": "linear"}
  ],
  "data": [
    {
      "id": "beermann1976_urine",
      "label": "Beermann 1976 (5 mg, oral)",
      "curve": "Aurine_hctz",
      "dataset": "Beermann1976_Tab1A",
      "x": "time",
      "y": "value",
      "yerr": null,
      "sel": {"label": "amount_urine_hctz5po_4"},
      "at": {"egfr": 1.0, "dose": 5.0},
      "conversion": "1/(297.7 g/mole)",
      "unit": null
    }
  ],
  "bands": [],
  "simulation": {
    "variant": "default",
    "end": 120.0,
    "points": 2,
    "x_unit": "hr",
    "preinit": {"BW": 75.0},
    "derived": {}
  },
  "limits": {"end": 1000000.0, "points": 2000, "knobs": 16, "grid": 64, "curves": 16}
}
```

A simulation takes the value of every knob a reader set, the points of every knob a grid runs over, the draws of the band it wants and the variant of the model, see below, and nothing else; the body below is a run of `renal_plasma`, whose two curves are one quantity in one unit:

```json
{"values": {"dose": 25.0}, "grid": {"egfr": 3}}
```

The points of a knob of the grid are a count, whose values are the ones a grid over the knob runs (`Knob.values`: its choices for a choice knob, `n` points from its `min` to its `max` for a range knob), or the values themselves, e.g. `{"crcl": [110.0, 45.0, 10.0]}`, each a value of the knob and given once, which is how a panel runs the values of a scan of its page. A knob of the grid takes no value, a knob which a request leaves out runs at its `default`, and a body which names an id the panel does not declare, or a field the request does not have, is a 422 before a model is loaded. So is a value its knob does not take in the declaration of the variant of the request - a value of a range knob outside `[min, max]`, a stop or not, a value of a choice knob which is none of its choices - and a grid over a choice knob of other points than its choices; the message names the knob, the value and what the knob takes, e.g. `The value 9.0 of the knob 'crcl' of the panel 'patient_plasma' is outside the bounds [10.0, 150.0].` The answer is the grid, one row per point in C order:

```json
{
  "contract": "panel/2",
  "spec_hash": "...",
  "x": [0.0, 1.0, 2.0],
  "dims": [
    {"id": "egfr", "label": "renal function", "unit": "dimensionless", "values": [0.4, 0.7, 1.0]}
  ],
  "curves": {
    "[Cve_hctz]": [
      [1.727788792509682e-45, 0.4247207865337207, 0.61515746136907],
      [1.727788792509682e-45, 0.3774826773795736, 0.5181364140723064],
      [1.727788792509682e-45, 0.34200231622543875, 0.4516395144971838]
    ],
    "[Cki_plasma_hctz]": [
      [6.348050654969098e-61, 0.3943226427434958, 0.5733082744820354],
      [6.348043125433088e-61, 0.33367381124285306, 0.4596838367900904],
      [6.348035595914937e-61, 0.28847389926841266, 0.3823005712958242]
    ]
  },
  "units": {"x": "h", "[Cve_hctz]": "μM", "[Cki_plasma_hctz]": "μM"},
  "provenance": {
    "model": "hctz",
    "panel": "renal_plasma",
    "model_sha256": "e47e40b60ff28f8d3a12b0b99d09482ed3cba8e239dcb5cd9cc14cadae48f82c",
    "variant": "default",
    "engine": "core",
    "sbmlsim": "0.22.0",
    "seconds": 0.2634315009927377,
    "created": "2026-11-13T06:49:03.777256+00:00"
  },
  "status": {"ok": true, "points": 3, "failed": []}
}
```

A grid is one request per figure and not one per movement of a knob: a renderer fetches it once and interpolates between its points while a knob moves. A point which did not integrate, a knob value the model does not simulate, is `null` in every curve and its flat index is in `status.failed`; the request stays a 200, since a model which does not integrate everywhere is a fact of the model and no error of the request.

A request which asks for `draws` is answered with the band of the uncertainty of the parameters next to its curves, see [The band of the parameters](#the-band-of-the-parameters).

A request may also name the `variant` of the model to simulate (`Project.variants`), which an app switches between, e.g. `{"values": {"crcl": 45.0}, "grid": {}, "variant": "female"}`: the declaration of the panel in that variant runs on the SBML of that variant, so the knobs, the derived targets and the curves are the ones that variant declares. Without one the declaration of the default variant runs on the variant it declares, else on the default variant of the project. A variant the project does not have is a 422 which names the model and its variants, and a panel the variant does not declare is a 404. The `spec_hash` covers the variant and the whole declaration, and `provenance.variant` says which one ran. The declaration and the data routes take the same variant as the query `variant`, so a renderer which switches the variant reads the declaration, the data and the curves of one variant.

### The band of the parameters

A model whose parameters were fitted carries the uncertainty of every fitted parameter in its SBML, the distribution of its draws as the distrib package states it (`sbmlsim.simulation.sampling.model_distributions`, written from the records of the adopted fits of the model). A panel which declares an `<uncertainty>` draws that uncertainty as a band around its curves: the parameters are drawn as a Latin hypercube of their distributions, every point of the grid is run once per draw with the parameters of that draw set before the initialization, and the answer carries the percentiles of those draws at every output time.

| attribute of `<uncertainty>` | what it is |
| --- | --- |
| `draws` | the draws a client asks for when its host names no number, `16` without; a request which names none runs no draw at all, since the draws are the work of the band |
| `maxDraws` | the draws of the sample, the most a request may ask for, `64` without and at most `256` |
| `level` | the level of the band, `0.9` without: the 5th and the 95th percentile of the draws of every output time |
| `seed` | the seed of the Latin hypercube, `0` without, at most `MAX_SEED` (2^64 - 1) and refused where it is declared, so the band of a model is the same band on every machine and in its static bundle |

The declaration states what a client may ask for, so a page reads the number from it and may let its reader move it; a request for more draws than the sample holds is a 422 which names both numbers, rather than a band of fewer draws than it asked for. The draws a request runs are the first ones of the sample: a prefix of a Latin hypercube is a sample of its own, so the band settles as a reader asks for more draws instead of jumping, and the answers of 16 and of 32 draws are two runs of one sample.

```json
{"values": {"dose": 25.0}, "draws": 16}
```

```json
{
  "contract": "panel/2",
  "spec_hash": "...",
  "x": [0.0, 1.0, 2.0],
  "dims": [],
  "curves": {"[Cve_hctz]": [[0.0, 0.42, 0.61]]},
  "units": {"x": "h", "[Cve_hctz]": "μM"},
  "status": {"ok": true, "points": 1, "failed": []},
  "uncertainty": {
    "draws": 16,
    "fit": "fit HCTZ_1",
    "level": 0.9,
    "band": {"[Cve_hctz]": [{"low": [0.0, 0.31, 0.5], "high": [0.0, 0.53, 0.72]}]},
    "curves": {"[Cve_hctz]": [[0.0, 0.39, 0.58], ["..."]]},
    "failed": [],
    "noise": {"[Cve_hctz]": {"kind": "log", "a": 0.0, "b": 0.0, "s": 0.31, "group": "Cve_hctz", "fit": "HCTZ_1"}},
    "prediction": {"[Cve_hctz]": [{"low": [null, 0.19, 0.31], "high": [null, 0.86, 1.18]}]}
  }
}
```

The `band` of a curve is one `low` and `high` per point of the grid, in the same C order as the rows of `curves`, so a band interpolates with a knob exactly as a curve does. The `curves` of the draws themselves travel for a request of one point alone, where their size is bounded - a page which shows the draws behind its band, or computes something of its own from them, reads them there; over a grid they stay behind, since the draws of every point would be the rows of the grid over again. `fit` is the name the uncertainties of the model share, the fit they were adopted from, and is empty for a model whose uncertainties carry none; the domains of the model (`sbmlsim.domains`, distrib uncertainties named `domain`) are no uncertainties of a fit and do not count. A draw which did not integrate is no member of the percentiles and its flat index, over the points of the grid and their draws, is in `uncertainty.failed`; the curves of the panel are the model at its own parameters whatever the draws do, and `status` is of them alone.

#### Prediction bands of a fitted error model

A fit of the likelihood which estimated an error model (`sbmlsim.fit.ErrorModel`) knows the noise of the observations of every error group. A curve whose selection is the observed quantity of a mapping of such a group in an adopted fit (`Project.fitted_noise`, the one group of that quantity in any experiment) also carries the prediction band of its observations: `uncertainty.noise[curve]` is the fitted noise (`kind`, `a` in the unit of the curve, `b`, `s`, the `group` and the `fit`) and `uncertainty.prediction[curve]` one `low` and `high` per point of the grid, as `band`. The observation of a draw `f` follows the error model at the fitted noise (`additive` `N(f, a^2)`, `proportional` `N(f, (b f)^2)`, `combined` `N(f, a^2 + (b f)^2)`, `log` `ln y ~ N(ln f, s^2)`), and the prediction band is the quantiles of the level of the band of the mixture of that noise over the draws: the exact roots of its distribution function (`sbmlsim_core.stats.prediction_band`), so the band of the draws (the confidence band of the curve) lies inside it where every draw is a member. The noise is the estimated part of the error model alone: the known SD of a row of data (`SD_i` of [Estimated error models](fitting.md#estimated-error-models)) is no part of it, so data of large errors of their own may lie outside, and an additive SD near 0 gives a prediction band near the band of the draws. A draw which did not integrate and, for `log`, a value which is not positive (e.g. before a dose) is no member, and a time without a member is `null`; where some draws are not positive the prediction band of `log` is of the positive ones, so its lower end may lie above the one of the band of the draws. A curve without a fitted error model, a curve of a linear conversion and a curve whose observable is in two error groups have none, and both maps are empty for a model without; the uncertainty of the noise parameters themselves is not drawn (their point estimates, a second-order part of the band). The static bundle carries the noise in the recipe (`panelbundle/8`) and the panel endpoint of sbmlsim-core answers the same bits.

The curves of a request and the draws of its band are two runs: the curves are shared with every request of that state whatever draws it asks for, and the draws are a run of their own, shared with every request which asks for the same ones ([One run per state of a page](#one-run-per-state-of-a-page)). The sample of a model is drawn once per model, number of draws and seed, by reading its SBML, and the `spec_hash` covers the draws, so a cache never answers a request for a band with a run without one.

The study data of `renal_urine` is `paneldata/1`, on the axis of its curves and in their units:

```json
{
  "contract": "paneldata/1",
  "series": [
    {
      "id": "beermann1976_urine",
      "label": "Beermann 1976 (5 mg, oral)",
      "x": [0.0, 12.0, 96.0, 168.0],
      "y": [0.0, 10.110849848841115, 13.873026536781996, 13.889821968424588],
      "yerr": null,
      "x_unit": "h",
      "unit": "μmol",
      "count": [1, 1, 1, 1]
    }
  ]
}
```

A series is every row its `select` children choose, whatever the horizon of the simulation: the study above measured the urine for a week, the panel simulates two hours. A panel which declares no study data is answered with an empty `series` and loads no model; every other one pays the load a run of the panel pays as well, since the units of its series are the ones its model resolves. A row whose time or value is no number is no point of a series, so the payload carries no `NaN`, which JSON has not.

The app of the model is `app/1`:

```json
{
  "contract": "app/1",
  "title": "Hydrochlorothiazide",
  "subtitle": "a physiologically based model of hydrochlorothiazide",
  "pages": [{"id": "renal", "title": "Renal impairment", "panels": ["renal_plasma", "renal_urine"], "scenarios": [], "size": "regular", "figure": false, "shown": [], "scan": [], "controls": "both"}],
  "variants": [],
  "citation": "Koenig et al. (2026)",
  "doi": "10.5281/zenodo.0000000",
  "licenses": ["CC BY-SA 4.0"],
  "figure": null,
  "information_figure": null,
  "shared": {
    "renal": [
      {
        "knob": {"id": "egfr", "label": "renal function", "target": "f_renal_function", "unit": "dimensionless", "kind": "choice", "min": null, "max": null, "steps": 5, "choices": [{"label": "impaired", "value": 0.4}, {"label": "mildly impaired", "value": 0.7}, {"label": "normal", "value": 1.0}], "default": 1.0},
        "panels": [
          {"id": "renal_plasma", "title": "Plasma concentration over the renal function"},
          {"id": "renal_urine", "title": "Urinary excretion over the renal function"}
        ]
      }
    ]
  },
  "heads": {
    "renal": [
      {"id": "renal_plasma", "title": "Plasma concentration over the renal function", "subtitle": "...", "kind": "panel", "columns": null},
      {"id": "renal_urine", "title": "Urinary excretion over the renal function", "subtitle": "...", "kind": "panel", "columns": null}
    ]
  },
  "variant": "default"
}
```

Next to the declaration of the app the body carries `shared`, which the service derives from the panels and which is no part of the declaration (neither of `Project.app` nor of an annotation): for every page, the knobs the shell of the page owns, the ones more than one of its panels declares and the ones a scenario of the page sets, each as the item of the `axes` of the panels which declare it and with the ids and the titles of those panels, in the order the first panel which declares one lists them. Every page has an entry, an empty list for a page whose panels share no knob and which has no scenario. With `?variant=` they are worked out of the panels of that variant, as `heads` are. The service works them out once, when it registers its models, which is also where it refuses a page whose panels declare one id differently, so a shell reads which controls a page shares from the app and never from the declarations of its panels. The example is shortened to one shared knob; the HCTZ page `renal` shares the dose as well.

Next to it the body carries `heads`, derived from the panels as `shared` is and no part of the declaration either: for every page, its panels in the order the page shows them, each with its id, its title and its subtitle as its declaration states them, its `kind`, and its `columns`, the columns of the plots of the spec of a live figure (`LiveFigure.columns`, the `grid.columns` of its `figure/1`) and `null` for a panel and a map panel, so a shell gives a figure of several columns a row of its own before it reads the figure. A shell lays out the head of each card with them before the panel has read its own declaration, so the head row of a row of cards is as tall as its tallest head from the first frame and a card does not move when the head of its panel arrives; the subtitles are elided in the example.

Last, the body names the `variant` it answers: the one a request names with `?variant=`, else the default variant of the project, which a request without one is answered with. A shell which reads the app knows by it which variant its controls and heads are of, so it needs no assumption about which variant the app lists first, and it refuses an answer of another variant than it asked for.

### One simulation per request, once

Every answer of a simulation is stored under its `spec_hash`, the sha256 of the canonical JSON of the resolved request: the model id, the whole declaration of the panel, the variant, the sha256 of the SBML file which was simulated, the values of every knob and the points of every axis, the settings of the simulator of the project and the versions of sbmlsim and sbmlsim-core (`VERSIONS` of `sbmlsim.serve.app`), since a body is served as immutable and the answer of another version of the engine, e.g. of a fix of it, must never be served from a cache under the hash of the one before it. A request which leaves a knob out therefore has the hash of the request which names its default, a presentation of many viewers who turn the same knob to the same value costs one simulation, and a changed panel or a changed model never answers under the hash of the one before it.

`GET /api/sim/{spec_hash}` serves a stored body by its hash alone, with `Cache-Control: public, max-age=31536000, immutable`, so a reader who follows a link of a hash fetches it once and a proxy may keep it. A hash which is not stored is a 404 of one fixed message whatever its shape, so the route tells a caller nothing but whether it holds the body it asks for. The cache keeps 256 MiB of bodies, the one used least recently is evicted until they fit, an answer larger than the whole cache is served and not kept, and it belongs to the application: two services in one process never serve each other's bodies. What it keeps is the encoded JSON of a response and not the response, so a hit is answered with those bytes and the server serializes nothing on its event loop, and the body of a miss is encoded in the thread of its request, inside the bound of the runner. A number of a body is about 20 bytes of JSON, so the four curves of the glimepiride page of pkdb_models over its largest grid, 64 points of 501 times, are about 2.6 MB and the cache keeps about a hundred of them, while an answer at the limits a panel may declare, 16 curves over 64 points of 2001 times, is about 41 MB, of which it keeps six; the answer of one point is kilobytes.

### One run per state of a page

The panels of a page ask for one state of their knobs at once, and the panels of a model which share a simulation (the same `PanelSimulation`, every field of it: the variant, the interval, the points, the output, the pre-initialization, the derived targets, the changes, the steady state and the shift) share its run: the first request of a state runs the scan once with the curves of every panel of the variant which shares the simulation, and the requests of the other panels at that state read their curves out of it without integrating. Four panels of one simulation on a page cost one run and not four, and every answer is the one its panel gives alone, bitwise.

A run is shared because the integrator of the engine takes its steps whatever a scan selects, so a curve does not change with the curves next to it.

A run is kept under what decides its numbers and never under a panel: the warm model, the sha256 of its SBML, the engine and the settings of the simulator, the times and the values of the pre-initialization and of the grid as the panel resolves them, each number as its exact double and in the order of their targets, which is the order the simulator gets them in. A panel whose knobs resolve to the scan of another panel is therefore answered by its run, whatever its knobs are called and in whichever order it declares them, as long as the run keeps its curves; a panel whose curves the run of its state lacks runs the state again with the curves of both, so two groups of panels of one state do not replace each other's run. The requests of one model run one at a time under its lock, and a request reads the kept runs after it took the lock, so a request of a state which is running waits for that run and reads it. A curve of another panel which the model cannot select is left out of the shared run, so a panel never fails the run of another one.

The runner keeps 64 MiB of runs, the one used least recently is evicted until they fit and a run larger than that is not kept: the panels of a page read a run within a second of it, and every answer is kept by the cache of the responses anyway. A run is measured by the bytes of its arrays: every curve of the panels which share its simulation, each at most 64 points of a grid of 2001 times of 8 bytes, 1.0 MB. The four curves of the glimepiride page of pkdb_models are 1.03 MB of a run at its largest grid, so the runner keeps 65 of them, and a run of one panel at the limits, 16 curves, is 16.4 MB, of which it keeps 4.

### One model never stalls the others

The server answers the routes which read a declaration, the study data and a simulation in a thread pool of 40 threads, and a request of a simulation holds its thread while it waits for the lock of its model, or for its load when the model is cold. The service therefore admits at most eight requests of one model at once (`MAX_WAITING` of `sbmlsim.serve.runner`, over the variants of the model, the requests of the study data included, which wait for the load of a cold model): one integrates and the others wait, which is what a page of four panels asks for at once, the simulation and the study data of each. A request beyond that is not queued: it is answered at once with a 503, the body `{"detail": "The service is busy, retry the request shortly."}`, which names nothing of the service, and the header `Retry-After: 2`, about one run of the grid of a page. A request which is answered from the cache of the responses is never refused, since it needs no model.

What this guarantees: one model holds at most eight threads of the server whatever its callers send, so the other models and every other route keep answering within their own time while one model is saturated, as long as fewer than five models are saturated at once. What it does not: the requests beyond the bound fail and are retried, and a model which is asked more than it integrates answers some of its callers late; a rate limit in the proxy decides who that is.

### The simulation experiments as jobs

A panel is a simulation of a second, which a request waits for. The simulation experiments of a model are minutes: they run their scans, evaluate their data and render their figures. They are therefore submitted and not awaited.

The routes of the jobs exist only in a service started with `--experiments` (`create_app(registry, experiments=True)`); without it they are the 404 of a route which does not exist and the service creates no store of jobs. One submission is a cheap request which costs minutes of a core, so a public deployment leaves them off, and a local service which runs the experiments of its models, e.g. for a lecture, turns them on.

```json
{"experiments": ["Beermann1976", "Patel1984"]}
```

The names are groups of the project or experiment classes of it, at most sixteen of them, and `all` is every experiment of the model in one name; a name the model does not have is a 422 and submits nothing. The answer is a 202 with the job which was created:

```json
{
  "contract": "panel/2",
  "id": "6b2f1a0c9d4e4f7a8b1c2d3e4f5a6b7c",
  "model": "hctz",
  "experiments": ["Beermann1976", "Patel1984"],
  "status": "queued",
  "created": "2026-11-13T09:12:44.118302+00:00",
  "message": "",
  "figures": []
}
```

A caller follows it with `GET /api/jobs/{job_id}` until its `status` is `done` or `failed`, and a finished job lists the static figures its run collected, as the paths a request of one of them names:

```json
{"figures": ["_figures/Patel1984_Fig1.svg", "_figures/Patel1984_Fig_pk.svg"]}
```

`GET /api/jobs/{job_id}/figures/_figures/Patel1984_Fig1.svg` serves that file. A path is resolved against the directory of its job and is served only when it is a file inside it, so a path of `..`, an absolute path and a symbolic link which leaves the directory are the same 404 as a figure which does not exist, and no path of the host is reachable. The rule is the directory and not the list, so the `index.html` of the report of a run and its datasets are served under the same route.

The service runs one job at a time, in a thread of its own, and keeps at most eight of them in flight, the queued and the running one together: a submission above that is a 429. A run is serial, one process and no pool, so a job occupies one core of the service for its minutes; a job which failed says so in its `message`, which names no path and carries no traceback, while the traceback is logged. What a service keeps is bounded as well: the records of at most 32 finished jobs with their directories, the oldest of which is dropped when a job finishes above that, so a service which runs for weeks does not fill its disk with reports nobody reads any more.

The figures of a run are drawn without a display: every figure is a chart drawn by the renderer of sbmlsim-core, so a job renders its figures in a thread of the server as `python -m sbmlsim.run` does in its process.

A job loads models of its own, in its own thread: it runs the experiments of the model as a script would, and its runner is not the one which keeps the panels of the service warm. The store runs one job at a time, so two runs never load or simulate at once, but a load in a job is not serialized against a panel of the same model, which is answered in the thread pool of the server while the job runs. Taking the lock of the panel runner for the length of a run would block every panel of that model for minutes, which is the opposite of what the service is for.

The jobs belong to the application and not to a directory the service keeps: they live below a temporary directory which is created with the first job and removed when the service stops, so a service which never runs one writes nothing, a job of a service which was restarted is a 404, and nothing of a run outlives it.

### The errors

| status | when | body |
| --- | --- | --- |
| 404 | a model which is not served, a panel the model does not declare | `{"detail": "'nope' is no model of this service."}`, which names the id of the request and nothing of the service |
| 404 | a model which declares no app | `{"detail": "This model declares no app."}` |
| 404 | a hash which is not stored | `{"detail": "No response is stored under this hash."}` |
| 404 | a job the service does not hold, a path which is no figure of one | `{"detail": "No job is stored under this id."}`, `{"detail": "This job has no such figure."}` |
| 503 | a request of a model which has as many requests in the service as it may, see [One model never stalls the others](#one-model-never-stalls-the-others) | `{"detail": "The service is busy, retry the request shortly."}` with the header `Retry-After: 2` |
| 429 | a submission to a service which runs as many experiments as it keeps in flight | `{"detail": "The service runs as many experiments as it can at once."}` |
| 422 | a request over the limits, a body of an unknown field, a value which is no number, an id of a knob or a variant of more than 128 characters (`MAX_ID`, in the body and in the query `variant`) | the `type`, the `loc` and the `msg` of at most ten errors, every part of a `loc` cut to 128 characters, never the input which was sent |
| 422 | an id which is no knob of the panel | the ids and the knobs the panel has; it is checked before a model is loaded and before the cache is read |
| 422 | a value a knob does not take, a grid of values its knob does not take or of a value twice, or a grid over a choice knob of a count of other points than its choices | the knob, the value and the bounds or the choices of the knob in the declaration of the variant of the request; it is checked before a model is loaded and before the cache is read |
| 422 | a variant the model does not have, or for the app one the app does not name | the model and its variants; it is checked before a model is loaded |
| 422 | a name which is no experiment of the model | the names and the groups and experiment classes the model has; it is checked before the job is created |
| 500 | every failure of the service, e.g. a declaration whose unit does not convert | `{"detail": "The request failed in the service."}`, logged with its traceback |

No error body carries a traceback, a path or anything of the configuration of the service.

### What a public deployment must set

The defaults are the ones of the teaching mode. A service which is reachable from the network is a deliberate act and needs all of this:

- **`--host 0.0.0.0` behind a reverse proxy which terminates TLS.** The service speaks plain HTTP and binds the loopback address without `--host`; a page on `https` can only talk to an `https` endpoint.
- **`--allow-origin` for every origin which embeds the panels.** Without one the API answers its own origin alone, which is right for the local mode and wrong for a public one.
- **No `--experiments`.** The routes of the jobs are off without it, and a public service keeps them off: one submission costs minutes of a core and a caller can keep the queue of the jobs full.
- **A rate limit and a body limit in the proxy.** An open simulation endpoint is remote compute. The limits above bound one request (and the models are the fixed list of `--model`), but nothing in the service bounds how many requests a caller makes; it has no authentication of its own either.
- **One process per service.** The warm models and the caches are of the process, so several workers would each load every model and keep caches of their own. A model integrates under its own lock, so one model answers one simulation at a time; scale by running more services behind the proxy rather than more workers in one. See [One model never stalls the others](#one-model-never-stalls-the-others) for what the service guarantees while a model is saturated.
- **A deadline of the simulations.** `--timeout` (30 s by default) bounds every simulation, so a value which does not end holds no thread of the server for longer; `--timeout 0` takes it away, which a public service does not.
- **`GET /healthz` as the probe.** It answers without loading a model, so it stays cheap while a model compiles.
- **Memory.** Every model which is asked for stays loaded for the life of the process, one per model and variant. On top of the models the caches take at most 320 MiB: 256 MiB of the answers of the simulations and 64 MiB of the runs the panels of a page share, see [One simulation per request, once](#one-simulation-per-request-once) and [One run per state of a page](#one-run-per-state-of-a-page); a service of several applications in one process has these caches per application.

## The static bundle

A page whose panels run without a server, e.g. an app of a model on GitHub Pages, answers the routes of the service inside the page: the engine sbmlsim-core runs the simulations in the browser of the reader, and the endpoint of the page reads everything else from a bundle which sbmlsim writes. `--export DIR` writes the bundle of every model of the command line and exits instead of serving:

```bash
python -m sbmlsim.serve --model hctz=examples.panels.hctz:PROJECT --export bundles
```

```text
bundles/hctz/bundle.json
bundles/hctz/models/<model key>/model.xml
```

The bundle is built from what the service has, so it carries the very bodies the routes answer: the models are checked as the service checks them at startup, and `bundle.json` holds, for every variant the app is served in (the default variant first, which the `variant` of the bundle names and a request without a `variant` gets, so the bundle carries its answers once), the body of `GET .../app` (`null` without an app), for every panel the bodies of `GET .../panels/{panel}` and `GET .../panels/{panel}/data` and the recipe of its simulation (`run`), for every map panel under `maps` the body of `GET .../maps/{map}` (`declaration`) and the recipe of the run of its panel of targets and zones (`run`), and for every live figure under `figures` the body of `GET .../figures/{figure}` (`declaration`) and the recipe of every one of its simulations by its key (`runs`). A page runs a map as a panel of one state, colours the polygon `k` of a readout with the value of the curve `targets[k]` at the time of its slider, and runs every simulation of a live figure and writes the curve of every binding, `curves[y]` of the run of its simulation over its `x`, into the `x` and the `y` of its element of the spec. The export needs no extra `web`; the directory of every bundle is written on stdout, and a bundle replaces the directory of an earlier export as a whole.

A scan of a page needs nothing new in the bundle: its values are in the body of the app, and a panel and a map panel run them as a grid of values over their knob, which the endpoint of the page runs from the recipe of the part as it runs a grid of a count (sbmlsim-core 0.56.0 and later; an older endpoint refuses a grid of values, and a grid of a map panel, with a 422).

The recipe leaves nothing of the semantics of a simulation to the page:

| field of `run` | what it is |
| --- | --- |
| `variant`, `model_sha256` | the variant which runs and the sha256 of its SBML, as the provenance of the service names them |
| `model` | the key of the model it runs on, in `models` |
| `start`, `end`, `points` | the interval of the simulation in the time unit of the model and the intervals of its grid, `points + 1` equidistant times from `start` to `end` |
| `output`, `times` | what the run outputs: `grid` without `changes` the times of the grid, each once, the curves interpolated onto them (the state after a dose at its time), as a panel has always run; every other run outputs its times exactly as sbmlsim simulates them, the grid with the times of the changes after the start for `grid`, the `times` (ascending, in the time unit of the model) for `times` and the steps of the integrator for `steps` (whose times differ by the point, so a panel of `steps` runs one point: a request of a grid is a 422 and a declaration of a band is refused); a time of a change after the start is two rows, the state before the change and the state after it, and the steps of the integrator an event of the model as two rows as well |
| `x`, `units` | the `x` and the `units` of the answer of the service, the times of its rows converted as the service converts them, a time of a change twice; `x` is `null` for the steps of the integrator, whose times the integration decides, and `x_factor` the factor from the time unit of the model to the unit of `x`, which a reader multiplies those times by |
| `steady_state` | the steady state every point starts from (`PanelSimulation.steady_state`, sbmlsim 0.64), `null` for none, else `{absolute_tolerance, relative_tolerance, max_time}`: the model is pre-initialized with the pre-initialization of the point and integrated to the steady state of that condition, which a page sends as the `steady_state` of the request of every point (`{preinit: [], ...steady_state}`), so a knob of the condition equilibrates again and a condition without a steady state is a failed point, `null` in the curves and in `status.failed` |
| `x_shift` | the `time_shift` of the simulation in the time unit of the model (sbmlsim 0.64), added to the time of the result: the `x` of an exact output carries it, and a page delivers the x of the steps of the integrator as `(t + x_shift) * x_factor`, the sum first and then the conversion, the order of the service; the `start`, the `end`, the `times` and the times of the changes stay in the time of the simulation |
| `curves` | per curve the selection of the model and the factor from the unit of the model to the delivered unit, the one its conversion converts from for a converted curve, which carries its `conversion` (`{factor, offset}`, sbmlsim 0.63): its value is the selection times the factor, then times the factor of the conversion plus its offset, the operations of the service |
| `preinit` | the pre-initialization of the panel, in the units of the model |
| `changes` | the changes of the simulation as `[time, target, value]`, in the units of the model, which set their target in the state before them at their time, the changes of one time together (the changes of a simulation of an experiment of a live figure), the changes of a number of every state of the knobs; a run of changes has no `dosing` |
| `forms` | the other changes (sbmlsim 0.63), only in a run which has them: `{time, target, constant, terms, at, when}`, a change of a formula as the form `constant + Σ factor * value(selection)` which the engine evaluates from its state just before the change (the `forms` of a change of `simulation/1` of sbmlsim-core), the constant and the factors numbers or trees of the knobs (`sbmlsim.simulator.formula.FormConstant`: `["knob", id]`, `["+", a, b]`, `["-", a, b]`, `["*", a, b]`, `["/", a, b]`, `["neg", a]`, and since `panelbundle/4` the power `["^", a, b]`, `["fn", name, ...]` of a function of numpy, the comparisons `["<", a, b]`, `["<=", a, b]`, `[">", a, b]`, `[">=", a, b]`, `["==", a, b]`, `["!=", a, b]`, the logic `["&&", a, b]`, `["||", a, b]`, `["!", a]`, each 1 or 0, and `["piecewise", v1, c1, ..., otherwise]`, a number read as a truth value true when it is not 0) which a page computes at the values of its knobs, a change of a number of a state a form without terms; the change belongs to the state of its `at` and, where `when` is no `null`, to the states at which the tree `when` is not 0 (`panelbundle/4`): a `piecewise` of the knobs is one form per value under the condition which chooses it |
| `knobs` | per knob its `target`, the `factor` and the `offset` from the unit of the knob into the unit of the target (`null` both for a knob without a target, the `offset` 0 but for a knob of a temperature in a unit with an offset, sbmlsim 0.60.1), the `parameter` the formulas of the derived targets read, and the `unit` of an axis of the grid over it |
| `dosing` | per dosing protocol its `target`, the knobs of its `dose`, `interval` and `duration` (or `null`) and the factors from the units of the knobs of the times into the time unit of the model (`interval_factor`, `duration_factor`) |
| `bindings` | of a live figure, beside its `declaration` and its `runs`: per bound element its `x` (`null` for the time of the run), its `y` and its `yerr` (`null` for none), each `{tree, factor, unit}`, the tree of its formula over the selections and the knobs (`sbmlsim.simulator.formula.formula_tree`: numbers, `["sel", selection]`, `["knob", id]`, `+ - * / ^`, `["neg", a]`, `["fn", name, ...]` of a function of numpy), which a page evaluates row by row on the curves of the run, the selections in the units of the model, the factor into the unit of its axis and that unit (sbmlsim 0.63); a binding of points (its `points` and `at` in the declaration) is evaluated on one row of the run of every point, the last row whose time with the shift is `at`, its formulas compiled against the model of its first point, every point of one variant |
| `seed` | the seed of the simulation (`PanelSimulation.seed`), only in a run of a panel which declares one: a page sends the seed of the point `i` of its run, `child_seed(seed, i)` of sbmlsim-core and the seed itself for the point 0, as the `seed` of its request, the point `i` of a grid, the draw `g * draws + d` of the band of the point `g` of a grid (the curves and the draws of a band are two runs), the patient `i` of a population and the point `i` of the grid of a map panel; a run of one state draws from the seed itself. A simulation of a live figure carries the seed of its point of the experiment, `child_seed(seed, i)` of the seed of the scan of its task for its point `i`, so the live figure draws what its static figure draws. A seed is an integer of `[0, 2^64)`, which a reader of the JSON parses without rounding it to a double |
| `uncertainty` | the sample of the band of a panel which declares one, `null` without: the `fit` it comes from, the `level`, the `seed`, the `default_draws` a client asks for, the `max_draws` it may ask for, the `parameters` of the model and the `draws`, one vector per draw in the order of the parameters and in the units of the model |

A value `v` of a knob sets its target to `v * factor + offset` and its parameter to `v`, and the pre-initialization of a point is these together with `preinit`. Every run of a variant, of a panel, a map panel or a live figure, runs on one SBML of the bundle, so a variant is compiled once (`models/<variant>/`, shared by variants of the same SBML): the SBML of the variant, and for a variant whose panels derive targets that SBML with a constant parameter `panel_knob__<knob id>` per knob a formula reads, the selector `panel_derived` (0) and an initial assignment of every derived target to the piecewise of the formula of each set of derived targets which derives it, where the selector is the number of the set, and else its value in the model (its own initial assignment or its value). A model key names the runs of one set of derived targets with their selections, the variant for the runs without one and `<variant>-<12 hex digits>` for a set, whose runs carry the selector at the number of the set in their `preinit` (sbmlsim 0.64); the keys of a variant name its one SBML and compiled model, so in sbmlsim 0.64 a reader of `panelbundle/3` read such a bundle as before (a bundle is of `panelbundle/4` since sbmlsim 0.66, which a reader of `panelbundle/3` refuses, of `panelbundle/5` since sbmlsim 0.67, of `panelbundle/7` since sbmlsim 0.74 and of `panelbundle/8` since sbmlsim 0.75). A target which a knob sets before the initialization keeps the value of the knob, which no initial assignment overrides. The MathML of a formula is written from the same parse tree the service evaluates it from, with the operations as written and the numbers as their doubles (`sbmlsim.simulator.formula.formula_mathml`), into the text of the SBML of the variant, whose numbers keep their texts (libsbml would write a double with 15 significant digits), so the model computes the derived targets the service computes. A derived target which is no parameter or compartment, or whose value an assignment or an algebraic rule gives, is refused, by the service when it starts and by the export alike (`sbmlsim.panel_sbml.rule_variables`); the variable of a rate rule, e.g. the bolus of an injection, is a derived target, since its initial value is the start of its integration, which the initial assignment sets as the service sets it before the initialization (sbmlsim 0.65.1). Every unit conversion of a curve, a dose and a time is a factor, a unit with an offset is refused there; a knob of a temperature in a unit with an offset converts by its factor and its offset, see [Units](#units). A dosing protocol (`PanelDosing`) adds the dose `v * factor` of its knob of the dose to its target again at the times `k * interval`, `k = 1, 2, ...`, while they are before the duration and the end (`sbmlsim.panel.dose_times`, at most `MAX_DOSES`), as a change of each time which increments the target in the state before it (the `increments` of a change of sbmlsim-core 0.6.0); at a time which is an output time the curve is the state after the dose.

A page runs the draws it was asked for, the first vectors of the sample, and reduces them to the band itself, so its band is the band of the service: both sides take the same sample, the Latin hypercube of the `seed` and the `max_draws` of the declaration, and the same percentiles of it. A page which asks for a band is a run per point of the grid and per draw, so a declaration keeps `max_draws` to what the reader of that page should wait for.

Each model of `models` names its SBML, the directory its compiled model goes to (sbmlsim-core writes `model.wasm` and `model.json` there), its variant, the selections of the curves of its panels, the settings of the integrator of the project in the names of sbmlsim-core (`relative_tolerance`, `absolute_tolerance`, `maximum_num_steps`, `maximum_time_step`, `initial_time_step`, `stiff`, `linear_solver`, `jacobian`; a setting sbmlsim-core has no field for is logged and not carried) and `absolute_tolerances`, the tolerance of every state by its id as the settings of the project give it (`SBMLModel.tolerances`, the tolerances of its request). Simulating the exported SBML with this recipe alone reproduces the answer of `POST .../simulate`, which `tests/serve/test_export.py` checks on the engine core, bitwise on the HCTZ demo. No number of a bundle is `NaN` or infinite; the export refuses them.

A formula of a change is carried as a form only where the form computes what the formula computes to the bit (`sbmlsim.simulator.formula.linear_forms`): a sum from the left of terms, a selection times a constant (`c * x`, `x * c`, `x`, `-x`), and at most one constant, the first or the second term, whose constants are the parts of the formula which read no selection, numbers, knobs and `time` with any operation of the math, a part of numbers alone computed by sbmlsim as numpy computes it; the arithmetic, the comparisons, the logic and `piecewise` are the ones of IEEE 754, done in the order of the formula, by the engine in the page and by the service alike, while the power and a function of a knob are the ones of the math library of the page, within 4 units in the last place of numpy, as the formulas of a live figure. A formula which is a `piecewise` whose conditions read the knobs alone is one form per value, under the condition of the knobs which chooses it (`when`), e.g. the loading dose `piecewise(loading, loading > 0, PODOSE_rap)`: the form `loading` where `loading > 0` and the form `0 + PODOSE_rap` else, so exactly one of them applies at every state, `tests/serve/test_loading_dose.py`. A form without a constant of its own starts its sum at 0, `0 + t`, which is `t` but for `t = -0.0`, whose sign it drops: the page sets `+0.0` where the service sets `-0.0` (no JSON of a request carries the sign of a zero). A formula change at the time of an event of the model followed by another formula change is folded by the service (and by an experiment) with the state of the plan's own simulation, the event included, since sbmlsim-core 0.58.0 (sbmlsim-core#258), so the page and the service answer it alike. The medium change `(1 - f)*[X_res] + f*X_fresh` is one; a formula of another shape, e.g. a power or a function of a selection, a product of two selections, a quotient of a selection or a condition of a `piecewise` which reads a selection, is refused by the service when it starts and by the export alike with a message which names the panel, the change and why, since a page could not run it as the service does. The page answers a change of a formula as the service does, bitwise: `tests/serve/test_protocols.py` runs the forms of the recipe with requests of the engine core, and sbmlsim-core compares its endpoint with the answers of the service in its tests (`js/test/panels-protocols.test.mjs`).

`panelbundle/6` is `panelbundle/5` with the answers of a request without a variant once: the bundle names its default variant as `variant`, a reader answers a request without a variant from the answers of that variant, and `answers` has no key `""` any more, where `panelbundle/5` carried the answers of the default variant under `""` as well. An endpoint of `panelbundle/5` refuses a bundle of `panelbundle/6` and the other way round. `panelbundle/7` is `panelbundle/6` with the `seed` of the run of a panel which declares one, which an endpoint of `panelbundle/6` (sbmlsim-core 0.78 to 0.80) would run without; it refuses a bundle of `panelbundle/7` and the other way round. `panelbundle/8` is `panelbundle/7` with the fitted noise of the observations of the curves of an uncertainty (`noise` of `uncertainty`, by the id of the curve `{kind, a, b, s, group, fit}`, `a` in the unit of the curve, see [Prediction bands](#prediction-bands-of-a-fitted-error-model)), whose prediction bands a reader answers as the service does; an endpoint of `panelbundle/7` (sbmlsim-core 0.81) would drop them, so it refuses a bundle of `panelbundle/8` and the other way round. No release of sbmlsim wrote `panelbundle/6`. A model whose request without a variant is answered otherwise than one which names its default variant, e.g. by a panel of the default variant which names another variant in its simulation and runs on it only for a request without a variant, has no bundle: the export refuses it with the parts which differ.

The web app of a model ([Web app](webapp.md)) is this bundle embedded into one HTML file with its models compiled, written without the time of the export (`build_bundle(..., stamped=False)`), so the same models give the same file.

## The contracts

`panel/2` (the declaration and the answer of a simulation), `mappanel/1` (a map panel), `livefigure/2` (a live figure and the answer of its simulation), `paneldata/1` (the study data), `app/1` (the pages of a model), `populationpanel/1` and `populationresult/1` (a population panel and the answer of a run of its patients, see [Population panels](#population-panels)) and `panelbundle/8` (the static bundle) are the exchange point of this feature. `panel/2` (sbmlsim 0.66) adds the reference bands of a panel (`bands`, `[{low, high, label}]`, empty without) to `panel/1`, since a renderer which ignored them would hide the range a reader judges the curves by. One key of `app/1` names two things by where it is read: `information_figure` of the declaration (`app_payload`, the annotation of a project) is the path of the SVG file below the root of the project, and `information_figure` of the answer of `GET /api/models/{model}/app` and of the bundle is the image itself, a `data:image/svg+xml;base64,` URL of that file, or `null`, which a shell shows as an image. `panelbundle/2` (sbmlsim 0.63) is the bundle of the changes of formulas and of states (`forms`), the converted curves (`conversion`) and the formulas of the bindings of a live figure (`bindings`, the runs of a figure in the units of the model), and `panelbundle/3` (sbmlsim 0.64) adds the steady state and the shift of a run (`steady_state`, `x_shift`), the curves of points of a live figure and one SBML per variant, which an endpoint of `panelbundle/2` would run without its steady states and its shifts, and `panelbundle/4` (sbmlsim 0.66) adds the forms of a condition of the knobs (`when`) and the constants of every operation of the knobs, whose forms of one `piecewise` an endpoint of `panelbundle/3` would run all at once, and its declarations are of `panel/2`, and `panelbundle/5` (sbmlsim 0.67) adds the population panels (`populations`, [Population panels](#population-panels)), which an endpoint of `panelbundle/4` would not see, and `panelbundle/6` names the default `variant` and carries its answers once, without the key `""`, and `panelbundle/7` (sbmlsim 0.74) adds the `seed` of a run, and `panelbundle/8` (sbmlsim 0.75) the fitted noise of the observations of the curves of an uncertainty: an endpoint reads one contract and refuses the other, so a page never draws a bundle it does not understand: the python side writes them and a renderer reads them, and neither knows anything else of the other.

What a renderer may rely on:

- **the version**, which every payload carries as `contract`: a renderer reads it and refuses a payload of a version it does not know, as `sbmlsim.panel.panel_from_payload` does on the python side;
- **plain JSON**, no type of sbmlsim and no python at all: objects, arrays, numbers, strings and `null`, where `null` is "no unit" and "no value" and nothing else;
- **the ids are data**: the ids of the models, panels, knobs, curves and series come from the payloads, so no model name and no entity of a model is built into a renderer;
- **the limits**, which the declaration of a panel carries under `limits`, so a renderer reads the bounds of the endpoint instead of carrying its own numbers;
- **one unit per axis**: the `units` of a simulation and the `unit` and `x_unit` of the series of the same panel state one unit unless a series declares a unit of its own, see [Units](#units);
- **the shape of a grid**: `curves[id]` is one row per point of `dims` in C order, `x` is the output times of every row, and a point which failed is `null` with its flat index in `status.failed`; the `band` of a curve of `uncertainty` is one `{low, high}` per point of the same order;
- **the names of the payload contract `panel/2` as they are**: the knobs of a declaration are its `axes` (each knob is a possible axis of a grid), the axes of the grid of an answer are its `dims`, and the most knobs of a panel are `limits.knobs`; the three names are frozen with the contract, and a renderer reads a knob of `axes` and an axis of `dims` by the same `id`;
- **an added field keeps the version unless a renderer must draw it**: a payload may grow a field within its version, so a renderer ignores the fields it does not know, while the python readers of this package are strict and refuse a field they do not know; a field which is removed, changes its meaning or must not be ignored is a new contract version, as the bands of `panel/2`, which a renderer of `panel/1` would leave out of the figure. The `icon` of a knob (sbmlsim 0.68) is such an added field of every contract which carries knobs: a renderer which ignores it draws the same curves, and a knob without one leaves it out, so its payload is the one it was.

What a renderer must not rely on:

- **the python behind it**: no class, no module and no name of sbmlsim is part of a contract, and either side may be replaced on its own as long as it speaks it;
- **the hash**: `spec_hash` is an opaque string; what goes into it is the business of the service and changes with it;
- **the provenance values**: `seconds` and `created` are of the run which computed a body, and a stored body carries the ones of the run which computed it first;
- **the error texts**: the message of a 404 or a 422 is for a human, the status code is the contract;
- **the extra fields of a request**: a request body forbids what it does not declare, so a renderer sends `values`, `grid`, `variant` and `draws` and nothing else;
- **a formula**: the derived targets of a panel are evaluated by the service, so a renderer reads them as declared text and never evaluates one.

## Where the pieces are

| what | where |
| --- | --- |
| the declaration, the payloads and the limits | `sbmlsim.panel` |
| the derivation of the live figures of an experiment | `sbmlsim.live`, `sbmlsim.plot.resolve.figure_elements` |
| the annotation of the SBML, its reader and its writer | `sbmlsim.panel_sbml` |
| the panels of a model, the overrides of a project and its app | `Project.panels_of`, `Project.maps_of`, `Project.live_figures_of`, `Project.panels`, `Project.variant_panels`, `Project.maps`, `Project.live_figures`, `Project.app`, see [Projects](project.md) |
| the demo of every feature, which the end to end tests of the renderer serve | `examples.panels.hctz:PROJECT`; for the map panels, the regions of knobs and the live figures `examples.panels.lobule:PROJECT`; for the changes of formulas, the protocols of changes and the converted readouts `examples.panels.protocols:PROJECT`; for an explorer page, its scans and a drawing which follows its knobs `examples.panels.explorer:PROJECT`; for the variants `examples.panels.hctz_variants:PROJECT_VARIANTS`, a device of the demo and no pattern to follow |
| the registry of the models and the runner of their panels | `sbmlsim.serve.runner` |
| the HTTP API, its bodies and the cache of the answers | `sbmlsim.serve.app`, `sbmlsim.serve.payload`, `sbmlsim.serve.cache` |
| the study data behind the curves | `sbmlsim.serve.data` |
| the runs of the simulation experiments as jobs | `sbmlsim.serve.jobs` |
| the command line | `sbmlsim.serve.cli`, `python -m sbmlsim.serve` |
| the static bundle and the MathML of a formula | `sbmlsim.serve.export`, `sbmlsim.simulator.formula.formula_mathml` |
| the population panels: the distributions and their compiler, the population SBML and the scores, the scalars | `sbmlsim.population`, `sbmlsim.population.compiler`, `sbmlsim.serve.population`, `sbmlsim.simulator.formula.scalar_tree`, `scalar_values`; the demo `examples.panels.population:PROJECT` |
