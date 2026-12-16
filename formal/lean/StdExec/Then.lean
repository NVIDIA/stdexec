import StdExec.OperationState

/-!
# The `then` operation state  (models `[exec.then]`)

`then(child, f)` connects the child to a receiver that transforms the child's
completion before forwarding it, and forwards `start` unchanged:

* `set_value(v)` becomes `set_value(f v)`, or `set_error(e)` if `f` throws;
* `set_error` and `set_stopped` pass through.

At the boundary the outer receiver sees, the `then` operation state therefore
behaves like the child with its completions transformed. The trace of the
`then` operation state is the child's trace under a map on completions.

The protocol is blind to what a completion carries, so a transformation that
maps each completion to exactly one completion preserves it. That is proved
once for an arbitrary transformation, then instantiated for `then`.
-/

namespace StdExec

variable {C D F : Type}

/-! ### Transforming the completions of a trace -/

/-- Apply `g` to the completion in an event; `start` is unchanged. -/
def Event.map (g : C → D) : Event C → Event D
  | .start => .start
  | .complete c => .complete (g c)

/-- The trace seen after transforming each completion with `g`. -/
def mapTrace (g : C → D) (tr : List (Event C)) : List (Event D) :=
  tr.map (Event.map g)

/-- The protocol cannot see what a completion carries. -/
theorem step_map (g : C → D) (p : Phase) (e : Event C) :
    step p (Event.map g e) = step p e := by
  cases p <;> cases e <;> rfl

/-- A transformed trace takes the same path through the phases. -/
theorem run_map (g : C → D) (tr : List (Event C)) :
    ∀ p, run p (mapTrace g tr) = run p tr := by
  induction tr with
  | nil => intro p; rfl
  | cons e es ih =>
    intro p
    simp only [mapTrace, List.map_cons, run, step_map] at ih ⊢
    simp only [ih]

theorem mapTrace_comp (f : C → D) (g : D → F) (tr : List (Event C)) :
    mapTrace g (mapTrace f tr) = mapTrace (g ∘ f) tr := by
  induction tr with
  | nil => rfl
  | cons e es ih =>
    simp only [mapTrace, List.map_cons] at ih ⊢
    rw [ih]
    cases e <;> rfl

/-- The behavior whose traces are the traces of `B`, transformed by `g`. -/
def Behavior.map (g : C → D) (B : List (Event C) → Prop) :
    List (Event D) → Prop :=
  fun tr' => ∃ tr, B tr ∧ tr' = mapTrace g tr

theorem Behavior.map_map (f : C → D) (g : D → F)
    (B : List (Event C) → Prop) :
    Behavior.map g (Behavior.map f B) = Behavior.map (g ∘ f) B := by
  funext tr''
  apply propext
  constructor
  · rintro ⟨tr', ⟨tr, hb, rfl⟩, rfl⟩
    exact ⟨tr, hb, mapTrace_comp f g tr⟩
  · rintro ⟨tr, hb, rfl⟩
    exact ⟨mapTrace f tr, ⟨tr, hb, rfl⟩, (mapTrace_comp f g tr).symm⟩

theorem Safe.map {g : C → D} {B : List (Event C) → Prop} (hs : Safe B) :
    Safe (Behavior.map g B) := by
  rintro _ ⟨tr, hb, rfl⟩
  obtain ⟨p, hp⟩ := hs tr hb
  exact ⟨p, by rw [run_map]; exact hp⟩

theorem Live.map {g : C → D} {B : List (Event C) → Prop} (hl : Live B) :
    Live (Behavior.map g B) := by
  rintro _ ⟨tr, hb, rfl⟩ hne
  have hne' : tr ≠ [] := by
    rintro rfl
    exact hne rfl
  obtain ⟨tr1, hb1, ⟨t, ht⟩, hc⟩ := hl tr hb hne'
  refine ⟨mapTrace g tr1, ⟨tr1, hb1, rfl⟩, ⟨mapTrace g t, ?_⟩, ?_⟩
  · rw [← ht]
    simp [mapTrace]
  · unfold Completed at hc ⊢
    rw [run_map]
    exact hc

/-- Transforming every completion preserves conformance. -/
theorem Conforms.map {g : C → D} {B : List (Event C) → Prop}
    (h : Conforms B) : Conforms (Behavior.map g B) :=
  ⟨h.1.map, h.2.map⟩

/-! ### `then` -/

variable {V W X E : Type}

/-- How the receiver `then` connects to the child transforms its completion.
`f` returns `Except.error e` when the callable throws `e`. -/
def thenCompletion (f : V → Except E W) : Completion V E → Completion W E
  | .value v =>
    match f v with
    | .ok w => .value w
    | .error e => .error e
  | .error e => .error e
  | .stopped => .stopped

/-- Errors pass through `then` unchanged. -/
theorem thenCompletion_error (f : V → Except E W) (e : E) :
    thenCompletion f (.error e) = .error e := rfl

/-- Stopped passes through `then` unchanged. -/
theorem thenCompletion_stopped (f : V → Except E W) :
    thenCompletion f .stopped = .stopped := rfl

/-- The behavior of the operation state of `then(child, f)`, given the
behavior `B` of the child's operation state. -/
def thenBehavior (f : V → Except E W)
    (B : List (Event (Completion V E)) → Prop) :
    List (Event (Completion W E)) → Prop :=
  Behavior.map (thenCompletion f) B

/-- **Preservation.** If the child's operation state conforms to the
protocol, so does the operation state of `then`: no completion before `start`,
exactly one after. -/
theorem then_conforms (f : V → Except E W)
    {B : List (Event (Completion V E)) → Prop} (h : Conforms B) :
    Conforms (thenBehavior f B) :=
  h.map

/-- `then` fusion at the level of completions: `then(then(s, f), g)` sends the
same completions as `then(s, v ↦ f v >>= g)`. -/
theorem thenCompletion_fusion (f : V → Except E W) (g : W → Except E X)
    (c : Completion V E) :
    thenCompletion g (thenCompletion f c) =
      thenCompletion (fun v => (f v).bind g) c := by
  cases c with
  | value v =>
    cases hfv : f v <;> simp [thenCompletion, hfv, Except.bind]
  | error e => rfl
  | stopped => rfl

/-- `then` fusion at the level of operation-state behavior. -/
theorem thenBehavior_fusion (f : V → Except E W) (g : W → Except E X)
    (B : List (Event (Completion V E)) → Prop) :
    thenBehavior g (thenBehavior f B) =
      thenBehavior (fun v => (f v).bind g) B := by
  unfold thenBehavior
  rw [Behavior.map_map]
  congr 1
  funext c
  exact thenCompletion_fusion f g c

end StdExec
