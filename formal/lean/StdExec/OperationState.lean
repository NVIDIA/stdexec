/-!
# The operation-state protocol  (models `[exec.opstate]`)

An operation state is observed at its boundary with its receiver. Two events
matter: the caller invokes `start`, and the operation state sends one
completion to the receiver. The protocol is:

* **Safety.** No completion is sent unless `start` was called, and at most one
  is ever sent.
* **Liveness.** Once `start` has been called, a completion is eventually sent.

Together: no completions if `start` is not called, exactly one if it is.

The model is a three-phase state machine, `idle → started → completed`.
Liveness is stated over finite traces: a *maximal* behavior (one that cannot
be extended) must not stop in the `started` phase. This encodes the fairness
assumption that an enabled completion is eventually taken; without it the
property is false for any sender that waits on an external event.
-/

namespace StdExec

/-- A completion, parameterized by what it carries. The three kinds mirror
`set_value`, `set_error` and `set_stopped`. -/
inductive Completion (V E : Type) where
  | value (v : V)
  | error (e : E)
  | stopped
  deriving DecidableEq

/-- An event at the operation-state/receiver boundary, where `C` is the type
of completions. -/
inductive Event (C : Type) where
  | start
  | complete (c : C)

/-- The phase of an operation state. -/
inductive Phase where
  | idle
  | started
  | completed
  deriving DecidableEq

variable {C : Type}

/-- The protocol's transition relation, as a partial function. `none` means
the event is a protocol violation in that phase. -/
def step : Phase → Event C → Option Phase
  | .idle, .start => some .started
  | .idle, .complete _ => none
  | .started, .start => none
  | .started, .complete _ => some .completed
  | .completed, _ => none

/-- Run a trace from a phase; `none` if some event violates the protocol. -/
def run : Phase → List (Event C) → Option Phase
  | p, [] => some p
  | p, e :: es => (step p e).bind (fun q => run q es)

/-- The number of completions in a trace. -/
def completions : List (Event C) → Nat
  | [] => 0
  | .complete _ :: es => completions es + 1
  | .start :: es => completions es

/-- Exactly the traces the protocol allows are `[]`, `[start]` and
`[start, complete c]`. -/
theorem run_idle {tr : List (Event C)} {p : Phase}
    (h : run .idle tr = some p) :
    (tr = [] ∧ p = .idle) ∨ (tr = [.start] ∧ p = .started) ∨
      (∃ c, tr = [.start, .complete c] ∧ p = .completed) := by
  cases tr with
  | nil => exact Or.inl ⟨rfl, (Option.some.inj h).symm⟩
  | cons e es =>
    cases e with
    | complete c => simp [run, step] at h
    | start =>
      cases es with
      | nil =>
        exact Or.inr (Or.inl ⟨rfl, (Option.some.inj h).symm⟩)
      | cons e2 es2 =>
        cases e2 with
        | start => simp [run, step] at h
        | complete c =>
          cases es2 with
          | nil =>
            exact Or.inr (Or.inr ⟨c, rfl, (Option.some.inj h).symm⟩)
          | cons e3 es3 => simp [run, step] at h

/-- **Safety, first half.** A completion in a valid trace is preceded by
`start`; contrapositively, no `start` means no completion. -/
theorem start_of_complete {tr : List (Event C)} {p : Phase}
    (h : run .idle tr = some p) (c : C) (hc : Event.complete c ∈ tr) :
    Event.start ∈ tr := by
  rcases run_idle h with ⟨rfl, _⟩ | ⟨rfl, _⟩ | ⟨c', rfl, _⟩
  · simp at hc
  · simp at hc
  · simp

/-- **Safety, second half.** A trace that ends in `completed` contains exactly
one completion. -/
theorem completions_of_completed {tr : List (Event C)}
    (h : run .idle tr = some .completed) : completions tr = 1 := by
  rcases run_idle h with ⟨_, hp⟩ | ⟨_, hp⟩ | ⟨c, rfl, _⟩
  · cases hp
  · cases hp
  · rfl

/-- A trace that cannot be extended: it is valid and does not stop in the
`started` phase (where a completion is still enabled). -/
def Maximal (tr : List (Event C)) : Prop :=
  ∃ p, run .idle tr = some p ∧ p ≠ .started

/-- **Liveness.** A maximal trace containing `start` is `start` followed by
exactly one completion. -/
theorem maximal_started {tr : List (Event C)} (h : Maximal tr)
    (hs : Event.start ∈ tr) : ∃ c, tr = [.start, .complete c] := by
  obtain ⟨p, hr, hne⟩ := h
  rcases run_idle hr with ⟨rfl, _⟩ | ⟨rfl, hp⟩ | ⟨c, rfl, _⟩
  · simp at hs
  · exact absurd hp hne
  · exact ⟨c, rfl⟩

/-- A maximal trace without `start` is empty: nothing happens until the
operation is started. -/
theorem maximal_not_started {tr : List (Event C)} (h : Maximal tr)
    (hs : Event.start ∉ tr) : tr = [] := by
  obtain ⟨p, hr, hne⟩ := h
  rcases run_idle hr with ⟨rfl, _⟩ | ⟨rfl, hp⟩ | ⟨c, rfl, _⟩
  · rfl
  · exact (hs (by simp)).elim
  · exact (hs (by simp)).elim

/-! ### Behaviors

The behavior of an operation state is the set of traces it can exhibit,
written as a predicate. -/

/-- A trace is protocol-valid. -/
def Valid (tr : List (Event C)) : Prop := ∃ p, run .idle tr = some p

/-- A trace ends in the `completed` phase. -/
def Completed (tr : List (Event C)) : Prop := run .idle tr = some .completed

/-- Every trace of the behavior respects the protocol. -/
def Safe (B : List (Event C) → Prop) : Prop := ∀ tr, B tr → Valid tr

/-- Every started trace of the behavior can be extended, within the behavior,
to a completed one. -/
def Live (B : List (Event C) → Prop) : Prop :=
  ∀ tr, B tr → tr ≠ [] →
    ∃ tr', B tr' ∧ List.IsPrefix tr tr' ∧ Completed tr'

/-- A behavior conforms to the operation-state protocol. -/
def Conforms (B : List (Event C) → Prop) : Prop := Safe B ∧ Live B

/-- In a live behavior, a started trace that cannot be extended within the
behavior has exactly one completion. -/
theorem exactly_one {B : List (Event C) → Prop} (hl : Live B)
    {tr : List (Event C)} (hb : B tr) (hne : tr ≠ [])
    (hmax : ∀ tr', B tr' → List.IsPrefix tr tr' → tr' = tr) :
    completions tr = 1 := by
  obtain ⟨tr', hb', hpre, hc⟩ := hl tr hb hne
  have := hmax tr' hb' hpre
  subst this
  exact completions_of_completed hc

end StdExec
