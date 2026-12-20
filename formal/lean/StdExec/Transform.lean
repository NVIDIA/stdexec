import StdExec.Domain

/-!
# `transform_sender`  (models `[exec.snd.transform]`, `[exec.domain.default]`,
`[exec.domain.indeterminate]`/2-3)

`transform_sender(sndr, env)` is where execution domains do their work. It
rewrites a sender in two passes:

* the *set-value pass* dispatches on the sender's completion domain, with the
  tag `set_value`;
* the *start pass* dispatches on the environment's domain, with the tag
  `start`.

In each pass a domain is asked to transform the sender. If that changes the
sender's type, the result is transformed again, with the domain recomputed
for the new sender, until the type stops changing (`transform-recurse`).

Everything here is at the level of types: `S` is the sender types, `E` the
environment types, and a domain is a `Dom D` as in `Domain.lean`.
`TransformSpec` gives the raw ingredients:

* `domTransform d p s e` — `d.transform_sender(tag, s, env)` for a domain tag
  `d`; `none` when that is ill-formed;
* `algTransform p s e` — `tag_of_t<Sndr>().transform_sender(tag, s, env)`,
  the algorithm's own transformation, which is what `default_domain` uses;
* `complDomain s e` — `get_completion_domain<>(get_env(s), env)`;
* `startDomain e` — `get_domain(env)`.

`transform-recurse` need not terminate, so it is a relation (`Recurse`), as
`RECURSE-QUERY` is in `SchedQueries.lean`.

Results:

* The result of a pass is a fixed point of that pass, and is unique
  (`Recurse.fixed`, `Recurse.unique`).
* `transformed_of_mem`: the mandate on `indeterminate_domain` makes dispatch
  on it agree with dispatch on each of its members.
* `transformed_of_covers`: if the domain dispatched on *covers* the domain the
  work is actually in, the result is as good as dispatching on the actual
  domain. This is what an advertised completion domain is for; it needs the
  two requirements the draft does not state, `SoundCt` and `DispatchSound`
  (cplusplus/sender-receiver#367, #368).
* `Transforms.equiv`: if each step preserves the sender's meaning, so does
  `transform_sender`.

Two further points:

* **The start pass is final.** This is by design. The start pass can produce a
  sender that the set-value pass would transform, and the set-value pass is
  not run again, so `transform_sender` is not idempotent (`twoPass_first`,
  `twoPass_second`). It is idempotent on a result that the set-value pass
  leaves alone (`Transforms.again`).
* **Termination is a requirement the draft does not state**
  (cplusplus/sender-receiver#371). A pass need not reach a sender whose type
  stops changing (`flip_diverges`). `Terminates`
  says that it does. Under it `transform_sender` is a total function
  (`transforms_exists`, `Transforms.unique`). `terminates_of_rank` gives a
  sufficient condition: some measure of the sender's type gets smaller each
  time a step changes it.
-/

namespace StdExec

/-- The two passes of `transform_sender`, named after the tag each passes to
the domain.

The tag says where the algorithm being customized does its work. An algorithm
that does its work in its receiver's completion functions has a `set_value`
transformation; one that does its work in `start` has a `start`
transformation, possibly as well as a `set_value` one. Every standard
algorithm is of the first kind, so the draft defines no `start`
transformations. -/
inductive Pass where
  /-- Dispatch on the sender's completion domain, with tag `set_value`. -/
  | setValue
  /-- Dispatch on the environment's domain, with tag `start`. -/
  | start
  deriving DecidableEq

/-- What sender types, domains and environment types provide to
`transform_sender`. -/
structure TransformSpec (S D E : Type) where
  /-- `d.transform_sender(tag, s, env)`, if well-formed. -/
  domTransform : D → Pass → S → E → Option S
  /-- `tag_of_t<Sndr>().transform_sender(tag, s, env)`, if well-formed. -/
  algTransform : Pass → S → E → Option S
  /-- `get_completion_domain<>(get_env(s), env)`, if well-formed. -/
  complDomain : S → E → Option (Dom D)
  /-- `get_domain(env)`, or `default_domain` if that is ill-formed. -/
  startDomain : E → Dom D
  /-- `default_domain`. -/
  defaultDomain : D

namespace TransformSpec

variable {S D E : Type} [DecidableEq D] (w : TransformSpec S D E)

/-- `default_domain().transform_sender(tag, s, env)`: the algorithm's own
transformation, or the sender unchanged. -/
def default (p : Pass) (s : S) (e : E) : S :=
  (w.algTransform p s e).getD s

/-- `transformed-sndr(dom, tag, s)`: the domain's transformation if that is
well-formed, and `default_domain`'s otherwise. An indeterminate domain always
defers to `default_domain`. -/
def transformed (dom : Dom D) (p : Pass) (s : S) (e : E) : S :=
  match dom with
  | .tag d =>
    if d = w.defaultDomain then w.default p s e
    else (w.domTransform d p s e).getD (w.default p s e)
  | .indet _ => w.default p s e

/-- `completion-domain(s)`. -/
def completionDomain (s : S) (e : E) : Dom D :=
  (w.complDomain s e).getD (.tag w.defaultDomain)

/-- The domain a pass dispatches on for a given sender: its completion domain
in the set-value pass, the start domain in the start pass. -/
def domOf (p : Pass) (s : S) (e : E) : Dom D :=
  match p with
  | .setValue => w.completionDomain s e
  | .start => w.startDomain e

/-- One step of a pass. -/
def step (p : Pass) (s : S) (e : E) : S :=
  w.transformed (w.domOf p s e) p s e

/-- `transform-recurse(dom, tag, s)` is `r`, where `dom` is the domain the
pass dispatches on for `s`. Every call the draft makes has that form: the two
initial calls, and each recursive call, which recomputes the domain for the
transformed sender. -/
inductive Recurse (p : Pass) (e : E) : S → S → Prop where
  /-- Stop when the transformation leaves the type unchanged. -/
  | stop {s : S} (h : w.step p s e = s) : Recurse p e s s
  /-- Otherwise transform the result again. -/
  | next {s r : S} (h : w.step p s e ≠ s)
      (hr : Recurse p e (w.step p s e) r) : Recurse p e s r

/-- `transform_sender(s, env)` is `r`: the set-value pass, then the start
pass. -/
def Transforms (e : E) (s r : S) : Prop :=
  ∃ tmp, w.Recurse .setValue e s tmp ∧ w.Recurse .start e tmp r

variable {w}

/-- The result of a pass is a fixed point of that pass. -/
theorem Recurse.fixed {p : Pass} {e : E} {s r : S} (h : w.Recurse p e s r) :
    w.step p r e = r := by
  induction h with
  | stop h => exact h
  | next _ _ ih => exact ih

/-- A pass has at most one result. -/
theorem Recurse.unique {p : Pass} {e : E} {s r : S} (h : w.Recurse p e s r) :
    ∀ r', w.Recurse p e s r' → r = r' := by
  induction h with
  | stop h =>
    intro r' h'
    cases h' with
    | stop _ => rfl
    | next hne _ => exact absurd h hne
  | next hne _ ih =>
    intro r' h'
    cases h' with
    | stop h => exact absurd h hne
    | next _ hr' => exact ih r' hr'

/-- `transform_sender` has at most one result. -/
theorem Transforms.unique {e : E} {s r r' : S} (h : w.Transforms e s r)
    (h' : w.Transforms e s r') : r = r' := by
  obtain ⟨t, h₁, h₂⟩ := h
  obtain ⟨t', h₁', h₂'⟩ := h'
  have := h₁.unique t' h₁'
  subst this
  exact h₂.unique r' h₂'

/-- The result of `transform_sender` is a fixed point of the start pass. It
need not be one of the set-value pass; see `twoPass_second`. -/
theorem Transforms.start_fixed {e : E} {s r : S} (h : w.Transforms e s r) :
    w.step .start r e = r := by
  obtain ⟨_, _, h₂⟩ := h
  exact h₂.fixed

/-- A sender that neither pass changes is its own transformation. -/
theorem transforms_self {e : E} {s : S} (h₁ : w.step .setValue s e = s)
    (h₂ : w.step .start s e = s) : w.Transforms e s s :=
  ⟨s, .stop h₁, .stop h₂⟩

/-- **The start pass is final.** Transforming the result of `transform_sender`
again leaves it alone, provided the set-value pass would not change it. The
draft does not run the set-value pass on the start pass's result, so without
that proviso the result can change; see `twoPass_not_idempotent`. -/
theorem Transforms.again {e : E} {s r : S} (h : w.Transforms e s r)
    (hv : w.step .setValue r e = r) : w.Transforms e r r :=
  transforms_self hv h.start_fixed

/-! ### Termination

Each step that continues a pass changes the sender's type, so a pass that
never stops is an unbounded sequence of distinct types. The draft has no
requirement that rules it out. -/

variable (w)

/-- Every pass, from every sender and in every environment, reaches a sender
whose type the pass leaves unchanged. -/
def Terminates : Prop :=
  ∀ p e s, ∃ r, w.Recurse p e s r

variable {w}

/-- **Under termination, `transform_sender` always has a result.** With
`Transforms.unique`, it is a total function. -/
theorem transforms_exists (h : w.Terminates) (e : E) (s : S) :
    ∃ r, w.Transforms e s r := by
  obtain ⟨t, ht⟩ := h .setValue e s
  obtain ⟨r, hr⟩ := h .start e t
  exact ⟨r, t, ht, hr⟩

/-- **A sufficient condition for termination.** If some measure of the
sender's type gets strictly smaller every time a step changes the type, every
pass terminates. The measure may depend on the pass and the environment. -/
theorem terminates_of_rank (rank : Pass → E → S → Nat)
    (h : ∀ p e s, w.step p s e ≠ s → rank p e (w.step p s e) < rank p e s) :
    w.Terminates := by
  intro p e
  have key : ∀ n s, rank p e s < n → ∃ r, w.Recurse p e s r := by
    intro n
    induction n with
    | zero => intro s hs; exact absurd hs (Nat.not_lt_zero _)
    | succ n ih =>
      intro s hs
      by_cases hfix : w.step p s e = s
      · exact ⟨s, .stop hfix⟩
      · have hlt := h p e s hfix
        obtain ⟨r, hr⟩ :=
          ih (w.step p s e) (Nat.lt_of_lt_of_le hlt (Nat.le_of_lt_succ hs))
        exact ⟨r, .next hfix hr⟩
  exact fun s => key (rank p e s + 1) s (Nat.lt_succ_self _)

/-! ### `indeterminate_domain` -/

variable (w)

/-- The mandate on `indeterminate_domain<ds...>::transform_sender`: each
listed domain's transformation is ill-formed, or has the same type as
`default_domain`'s. -/
def IndetOK (ds : List D) (p : Pass) (s : S) (e : E) : Prop :=
  ∀ d, d ∈ ds →
    w.domTransform d p s e = none ∨
      w.domTransform d p s e = some (w.default p s e)

variable {w}

/-- **Under its mandate, dispatching on an indeterminate domain agrees with
dispatching on each of its members.** So it does not matter which of them the
work is really in. -/
theorem transformed_of_mem {ds : List D} {p : Pass} {s : S} {e : E}
    (h : w.IndetOK ds p s e) {d : D} (hd : d ∈ ds) :
    w.transformed (.tag d) p s e = w.transformed (.indet ds) p s e := by
  simp only [transformed]
  split
  · rfl
  · rcases h d hd with h | h <;> simp [h]

/-! ### Dispatching on a domain that covers the actual one

`le x y` reads: dispatching on `y` is sound for work in `x` (`SoundCt` in
`Domain.lean`). For `transform_sender` that has to mean something about the
senders it produces. `DispatchSound` says what: transforming with `y` gives a
sender that is as good as the one `x` would have given, where "as good as" is
an equivalence `equiv` on sender types, such as having the same completions.

The draft states neither requirement. -/

variable (w)

/-- Dispatching on a more general domain gives an equivalent sender. -/
def DispatchSound (le : D → D → Prop) (equiv : S → S → Prop) : Prop :=
  ∀ x y p s e, le x y →
    equiv (w.transformed (.tag x) p s e) (w.transformed (.tag y) p s e)

variable {w}

/-- **If the domain dispatched on covers the domain the work is in, the
result is equivalent to dispatching on the actual domain.** For an
indeterminate domain this also needs its mandate. -/
theorem transformed_of_covers {le : D → D → Prop} {equiv : S → S → Prop}
    {ct : D → D → Option D} (hct : SoundCt le ct)
    (hd : w.DispatchSound le equiv) {dom : Dom D} {x : D} {p : Pass} {s : S}
    {e : E} (hc : dom.Covers ct x)
    (hi : ∀ ds, dom = .indet ds → w.IndetOK ds p s e) :
    equiv (w.transformed (.tag x) p s e) (w.transformed dom p s e) := by
  obtain ⟨y, hy, hle⟩ := hc.sound hct
  cases dom with
  | tag d =>
    simp only [Dom.tags, List.mem_singleton] at hy
    subst hy
    exact hd _ _ p s e hle
  | indet ds =>
    have hm : w.transformed (.tag y) p s e = w.transformed (.indet ds) p s e :=
      transformed_of_mem (hi ds rfl) hy
    rw [← hm]
    exact hd _ _ p s e hle

/-! ### Preserving the sender's meaning -/

variable (w)

/-- Each step the draft takes gives an equivalent sender. -/
def Preserving (equiv : S → S → Prop) : Prop :=
  ∀ p s e, equiv s (w.step p s e)

variable {w}

/-- If each step preserves the sender's meaning, so does a pass. -/
theorem Recurse.equiv {equiv : S → S → Prop} (hrefl : ∀ s, equiv s s)
    (htrans : ∀ a b c, equiv a b → equiv b c → equiv a c)
    (hp : w.Preserving equiv) {p : Pass} {e : E} {s r : S}
    (h : w.Recurse p e s r) : equiv s r := by
  induction h with
  | stop _ => exact hrefl _
  | next _ _ ih => exact htrans _ _ _ (hp _ _ _) ih

/-- **If each step preserves the sender's meaning, so does
`transform_sender`.** -/
theorem Transforms.equiv {equiv : S → S → Prop} (hrefl : ∀ s, equiv s s)
    (htrans : ∀ a b c, equiv a b → equiv b c → equiv a c)
    (hp : w.Preserving equiv) {e : E} {s r : S} (h : w.Transforms e s r) :
    equiv s r := by
  obtain ⟨t, h₁, h₂⟩ := h
  exact htrans _ _ _ (h₁.equiv hrefl htrans hp) (h₂.equiv hrefl htrans hp)

end TransformSpec

/-! ### `transform_sender` is not idempotent

Three sender types and one domain other than the default (`true`), which is
the start domain. In the start pass the domain turns `a` into `b`. The
completion domain of `b` is that same domain, which in the set-value pass
turns `b` into `c`.

So `transform_sender(a)` is `b`: the set-value pass ran first, when the sender
was still `a`. But `transform_sender(b)` is `c`. The start pass produced a
sender that the set-value pass would transform, and that pass is over.

This is by design: the start pass is final. -/

inductive Snd3 where
  | a
  | b
  | c
  deriving DecidableEq

/-- See the section comment. -/
def twoPass : TransformSpec Snd3 Bool Unit where
  domTransform := fun d p s _ =>
    match d, p, s with
    | true, .start, .a => some .b
    | true, .setValue, .b => some .c
    | _, _, _ => none
  algTransform := fun _ _ _ => none
  complDomain := fun s _ =>
    match s with
    | .b => some (.tag true)
    | _ => none
  startDomain := fun _ => .tag true
  defaultDomain := false

theorem twoPass_first : twoPass.Transforms () .a .b :=
  ⟨.a, .stop rfl, .next (by decide) (.stop rfl)⟩

theorem twoPass_second : twoPass.Transforms () .b .c :=
  ⟨.c, .next (by decide) (.stop rfl), .stop rfl⟩

/-- Transforming the result of `transform_sender` again changes it. -/
theorem twoPass_not_idempotent :
    ¬ twoPass.Transforms () .b .b := by
  intro h
  have := h.unique twoPass_second
  cases this

/-! ### A pass need not terminate

A domain whose start-pass transformation turns `a` into `b` and `b` back into
`a`. In C++ this is unbounded template recursion. -/

/-- See the section comment. -/
def flip : TransformSpec Snd3 Bool Unit where
  domTransform := fun d p s _ =>
    match d, p, s with
    | true, .start, .a => some .b
    | true, .start, .b => some .a
    | _, _, _ => none
  algTransform := fun _ _ _ => none
  complDomain := fun _ _ => none
  startDomain := fun _ => .tag true
  defaultDomain := false

/-- The start pass has a result only from the sender neither rule touches. -/
theorem flip_recurse {s r : Snd3} (h : flip.Recurse .start () s r) :
    s = .c := by
  induction h with
  | @stop s h =>
    cases s
    · exact absurd h (by decide)
    · exact absurd h (by decide)
    · rfl
  | @next s _ hne _ ih =>
    cases s
    · exact absurd ih (by decide)
    · exact absurd ih (by decide)
    · exact (hne rfl).elim

/-- `transform_sender(a)` has no result. -/
theorem flip_diverges (r : Snd3) : ¬ flip.Transforms () .a r := by
  rintro ⟨t, h₁, h₂⟩
  have ht : t = .a := by
    cases h₁ with
    | stop _ => rfl
    | next hne _ => exact absurd rfl hne
  subst ht
  exact absurd (flip_recurse h₂) (by decide)

/-- So this domain does not meet the termination requirement. -/
theorem flip_not_terminates : ¬ flip.Terminates := by
  intro h
  obtain ⟨r, hr⟩ := TransformSpec.transforms_exists h () .a
  exact flip_diverges r hr

end StdExec
