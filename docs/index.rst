:html_theme.sidebar_secondary.remove: true

Fair-Seldonian
==============

.. rst-class:: fs-tagline

**Train a model that provably satisfies a fairness constraint — or refuses.**

Given a behavioural constraint and a confidence level :math:`\delta`, the
Quasi-Seldonian Algorithm (QSA) returns a model satisfying the constraint with
probability :math:`\geq 1 - \delta`, or returns **No Solution Found**. It never
returns a model it cannot certify.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: sd-mb-4

   .. grid-item-card:: :octicon:`shield-check;1.1em;sd-mr-2` Never an unsafe model
      :link: theory
      :link-type: doc

      The safety test runs on data held out from candidate selection, so the
      guarantee is a genuine high-confidence bound rather than a training-set
      measurement.

   .. grid-item-card:: :octicon:`law;1.1em;sd-mr-2` Five fairness definitions
      :link: fairness_constraints
      :link-type: doc

      Demographic parity, equal opportunity, equalized odds, error rate and
      error-rate parity — ready to use, or write your own in the constraint
      domain-specific language (DSL).

   .. grid-item-card:: :octicon:`meter;1.1em;sd-mr-2` Tighter bounds
      :link: variants
      :link-type: doc

      Affine-form compilation roughly halves the slack over interval arithmetic,
      worth about 4x the data at a fixed confidence level.

   .. grid-item-card:: :octicon:`sliders;1.1em;sd-mr-2` Choose your inequality
      :link: inequalities
      :link-type: doc

      Hoeffding, empirical Bernstein and betting intervals are distribution-free;
      Student's t is available for comparison against the literature.

.. card:: How optimizer choice affects certified model performance
   :link: examples/adam_fairness_benchmark
   :link-type: doc
   :class-card: sd-mb-4

   Across 12 Adult splits, Adam raised balanced accuracy from 49.2% to 60.0%
   compared with Powell, while positive-class recall fell from 42.0% to 29.2%.
   Compare both optimizers with Fairlearn, AIF360, and logistic regression
   across demographic-parity targets on Adult and COMPAS.

Get started
-----------

.. code-block:: bash

   pip install fair-seldonian

.. code-block:: python

   from fair_seldonian import QSA, SeldonianConfig, data_split, demographic_parity, get_data

   data = get_data(N=20000, features=5, t_ratio=0.5,
                   tp0_ratio=0.4, tp1_ratio=0.6, random_seed=42)
   X_te, Y_te, T_te, X_tr, Y_tr, T_tr = data_split(
       frac=0.6, all_data=data, random_state=1, m_test=0.2)

   config = SeldonianConfig(constraint=demographic_parity(epsilon=0.2), delta=0.05)
   result = QSA(X_tr, Y_tr, T_tr, "opt", None, None, config)

   if result.passed_safety:
       print(f"certified: bound <= {result.diagnostics.safety_upper_bound:+.4f}")
   else:
       print(f"no solution ({result.diagnostics.failure_mode})")

.. seealso::

   :doc:`quickstart` walks through the same example in detail, and
   :doc:`examples/index` has runnable notebooks including one on UCI Adult.

.. list-table::
   :widths: 20 80

   * - **Repository**
     - `github.com/parulgupta1004/fair-seldonian <https://github.com/parulgupta1004/fair-seldonian>`_
   * - **Python**
     - 3.10+

.. toctree::
   :hidden:
   :maxdepth: 2

   getting-started
   concepts
   examples/index
   API reference <api/fair_seldonian>
