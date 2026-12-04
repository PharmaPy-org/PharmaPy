Scheduling a simulated reference batch
=======================================

A State-Task Network (STN) represents material inventories as states and
processing operations as tasks that occupy equipment. This example solves two
isothermal batch reactors through ``SimulationExec`` and exports the solved
batch sequence to an indexed STN JSON instance. The reaction and timing are
synthetic demonstration inputs. The property database ships with the checkout.

From the checkout root, use the locked Assimulo environment to run both
reactors and write the instance.

.. code-block:: bash

   pixi run -e assimulo python -m doc.online_docs.examples.stn_batch_example batch-stn.json

The first reactor processes a batch for 25 s and the second for 43 s. The
20 s grid therefore reserves two and three periods, respectively. The feed,
intermediate, and product are complete liquid mixtures, each approximately
0.782 kg (from a synthetic 2 L concentration fixture whose inventory density
is approximately 391 kg/m³, rather than the ~892 kg/m³ ideal-mixing property
density reported by ``Outlet.getDensity()``). The storage limits and feed
inventory each allow one batch. A withdrawal of one product batch at period
five requires the first reactor to start at period zero and the second to
start at period two. The buffer holds material which the downstream task can
take at the same grid point at which it is released. Transfer, startup, and
turnaround have zero length in this example.

Example source
--------------

.. literalinclude:: stn_batch_example.py
   :language: python

Data available to the scheduler
-------------------------------

``PharmaPy.Scheduling.export_batch_stn`` takes a solved ``SimulationExec``
and a mapping from selected unit names to ``BatchTask`` declarations. A
``BatchTask`` names one resource and the amounts consumed and produced per
reference batch [kg], by material state. Use the same state on either side
of a direct edge between selected units to represent a handoff. If you omit
an intermediate unit, specify how its transfers and timing enter the scheduling
model. Export immediately after a successful solve. The physical durations
span the full retained result. For a reactor continued across solves, declare
the masses for that entire span or start from a fresh batch. Continuous units
(where ``is_continuous`` is true and ``time_processing`` is only a simulation
horizon) are rejected with ``ValueError``.

Give tasks the same equipment identifier if they compete for the same unit.
Supply finite physical storage limits, initial inventory, and product demand
for the scenario. Document how you obtained these quantities and which material
streams the scheduling boundary covers.

Exported JSON schema
--------------------

The discrete-time STN formulation follows Kondili, Pantelides, and Sargent
(1993, *Computers & Chemical Engineering*, 17(2), 211–227) and Shah,
Pantelides, and Sargent (1993, *Computers & Chemical Engineering*, 17(2),
229–244). The JSON key names and record layout below define PharmaPy's own
fixed-batch export contract.

Every indexed parameter table is a JSON list of
``{"index": ..., "value": ...}`` objects with sparse semantics: absent ``S0``
and ``demand`` entries are zero, and absent arc or compatibility entries are
unavailable. Task order in ``I`` follows ``simulation.execution_names``;
resource order in ``J`` follows first appearance across tasks; state order in
``K`` follows ``storage_capacities_kg``.

.. list-table:: Fixed-batch STN JSON contract
   :header-rows: 1

   * - Key(s)
     - Representation / ``index`` format
     - Value and units
   * - ``I``, ``J``, ``K``
     - Arrays of unique strings
     - Tasks, equipment resources, and material states [-]
   * - ``delta``
     - Scalar float
     - Positive finite discrete period width [s]
   * - ``lastT``
     - Scalar integer
     - Final grid period index [-] (discrete grid is ``0..lastT``)
   * - ``I_i_k_minus``, ``I_i_k_plus``
     - Records indexed ``[task, state]``
     - Integer ``1`` [-], input/output material-arc indicators
   * - ``rho_minus``, ``rho_plus``
     - Records indexed ``[task, state]``
     - Positive finite float [kg / kg of reference input batch]
   * - ``I_i_j_prod``
     - Records indexed ``[task, resource]``
     - Integer ``1`` [-], task-equipment compatibility indicator
   * - ``tau_p``
     - Records indexed ``[task, resource]``
     - Positive physical processing duration [s]
   * - ``tau``
     - Records indexed ``[task, resource]``
     - Positive integer reserved periods [-] (``ceil`` to grid endpoint)
   * - ``beta_min``, ``beta_max``
     - Records indexed ``[task, resource]``
     - Equal fixed reference input batch mass [kg]
   * - ``gamma``
     - Records indexed by ``state`` string
     - Finite nonnegative storage capacity [kg]
   * - ``S0``
     - Records indexed by ``state`` string
     - Finite nonnegative initial inventory [kg]
   * - ``demand``
     - Records indexed ``[state, period]``
     - Finite nonnegative scheduled withdrawal [kg] at integer period
   * - ``cost``
     - Empty array ``[]``
     - No cost-entry contract yet; zero per-start cost in this prototype

Include every material input in ``BatchTask.inputs_kg``. If you omit a
discharge or loss from the scheduling inventory, the sum of the tracked output
coefficients ``rho_plus`` is less than one. If numerical or measurement
uncertainty exceeds arithmetic roundoff, pass a justified absolute allowance
[kg] as ``mass_balance_tolerance_kg``. The export keeps the declared material
yields rather than clipping or normalizing them. Holding ``beta_min`` and
``beta_max`` equal keeps the scheduling instance at the simulated operating
point.

Timing semantics: a task starting at period ``t`` occupies its equipment over
``[t, t + tau)``, consumes inputs at ``t``, and releases outputs at
``t + tau``. Completion and downstream consumption may occur at the same grid
point. Every task start must finish within ``0..lastT``, and initial inventory
``S0`` is available before period-zero events. Exporting validates the declared
data but does not itself solve or establish schedule feasibility. Use this
start-consumption/completion-release approximation only when the batch boundary
appropriately represents the transfers; for a semibatch unit
(``is_continuous = False``), declare total feed in ``inputs_kg`` and record the
start-consumption approximation explicitly.

Not implemented in this prototype
---------------------------------

The following capabilities remain out of scope for this initial fixed-batch
prototype and are deferred to follow-up work (including `#367
<https://github.com/PharmaPy-org/PharmaPy/issues/367>`_):

* Resource-Task Network (RTN) export.
* Variable batch size (``beta_min < beta_max``) and sourced per-start costs
  (``cost``).
* Sequence-dependent changeovers, cleaning, and turnaround times.
* Continuous units (rejected at export with ``ValueError``).
* Multiple alternative equipment options per task.
* Per-edge named outlets for multi-outlet units
  (`#340 <https://github.com/PharmaPy-org/PharmaPy/issues/340>`_).

Interface decisions for the next prototype
------------------------------------------

* `Declarative flowsheets <https://github.com/PharmaPy-org/PharmaPy/issues/348>`_
  can supply the executed graph and use the same unit names in the scheduling
  declarations. Authoring remains upstream of the export. Scheduling-specific
  material identities and equipment assignments are explicit case inputs.
* `Cost reporting <https://github.com/PharmaPy-org/PharmaPy/issues/151>`_
  should provide a sourced cost per task start before populating the STN
  ``cost`` table. The example leaves the table empty for a feasibility
  demonstration. Keep material and utility amounts in their reported bases
  until a cost model maps them to a per-start amount.
* For the `full scheduling export <https://github.com/PharmaPy-org/PharmaPy/issues/367>`_,
  retain the declared material amounts and physical durations for RTN and add
  explicit equipment acquisition and release as resource changes. For the
  `bioconjugation sequence <https://github.com/PharmaPy-org/PharmaPy/pull/530>`_,
  connect reduction, conjugation, desalting, and purification through distinct
  intermediate states. Use the case's total solution masses [kg] to derive
  coefficients, and record each occupancy and storage limit before choosing
  the grid.
  Different equipment-dependent recipes, distributed transfers, and changeovers
  require their own case data and verification.
