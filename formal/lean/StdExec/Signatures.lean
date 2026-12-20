import StdExec.Then

/-!
# Completion signatures  (models `[exec.cmplsig]`, `[exec.getcomplsigs]`)

A completion signature is one of three shapes: `set_value_t(Ts...)`,
`set_error_t(E)` or `set_stopped_t()`. A completion has the same three shapes
with run-time payloads in place of types. So we model a signature as a
completion whose payloads are *types*: value arguments are a list of types, the
error is a type.

    Sig T = Completion (List T) T

where `T` is an abstract universe of types. Validity of the shapes (value
arguments are object or reference types, no `set_value_t(void)`) is then true
by construction.

A `completion_signatures<Fns...>` is a *set* of signatures: its elements are
unique. We model it as a list that carries a proof of `Nodup`. Order is not
semantically meaningful, so equality of packs is set-equivalence
(`Sigs.Equiv`), which for duplicate-free lists is the same as being a
permutation of one another. The operations that build packs (union and
transformation) remove duplicates.

The link to the operation-state model is `Allowed`: a behavior is allowed by
a signature set when every completion it can send has a shape in the set.
-/

namespace StdExec

/-! ### Duplicate removal -/

section Dedup

variable {α : Type} [DecidableEq α]

/-- Keep the last occurrence of each element. -/
def dedup : List α → List α
  | [] => []
  | a :: l => if a ∈ l then dedup l else a :: dedup l

theorem mem_dedup {l : List α} {x : α} : x ∈ dedup l ↔ x ∈ l := by
  induction l with
  | nil => simp [dedup]
  | cons a l ih =>
    by_cases h : a ∈ l
    · simp only [dedup, h, ↓reduceIte]
      rw [ih]
      constructor
      · exact List.mem_cons_of_mem a
      · intro hx
        rcases List.mem_cons.1 hx with rfl | hx
        · exact h
        · exact hx
    · simp only [dedup, h, ↓reduceIte]
      rw [List.mem_cons, List.mem_cons, ih]

theorem nodup_dedup (l : List α) : (dedup l).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a l ih =>
    by_cases h : a ∈ l
    · simp only [dedup, h, ↓reduceIte]
      exact ih
    · simp only [dedup, h, ↓reduceIte]
      exact List.nodup_cons.2 ⟨fun hm => h (mem_dedup.1 hm), ih⟩

end Dedup

/-! ### Shapes and projections -/

/-- The payload accessors that the gather helpers use. -/
def Completion.value? {V E : Type} : Completion V E → Option V
  | .value v => some v
  | _ => none

def Completion.error? {V E : Type} : Completion V E → Option E
  | .error e => some e
  | _ => none

def Completion.isStopped {V E : Type} : Completion V E → Bool
  | .stopped => true
  | _ => false

/-- A completion signature: a completion whose payloads are types. -/
abbrev Sig (T : Type) := Completion (List T) T

/-- A `completion_signatures<...>`: a set of signatures, held as a list
without repetition. -/
structure Sigs (T : Type) where
  list : List (Sig T)
  nodup : list.Nodup

namespace Sigs

variable {T U : Type}

/-! ### Set-equivalence -/

/-- Two packs are equivalent when they hold the same signatures, regardless of
order. -/
def Equiv (a b : Sigs T) : Prop := ∀ s, s ∈ a.list ↔ s ∈ b.list

theorem Equiv.refl (a : Sigs T) : Equiv a a := fun _ => Iff.rfl

theorem Equiv.symm {a b : Sigs T} (h : Equiv a b) : Equiv b a :=
  fun s => (h s).symm

theorem Equiv.trans {a b c : Sigs T} (h₁ : Equiv a b) (h₂ : Equiv b c) :
    Equiv a c :=
  fun s => (h₁ s).trans (h₂ s)

/-- Since the elements are unique, equivalent packs are permutations of one
another: only the order can differ. -/
theorem equiv_iff_perm {a b : Sigs T} :
    Equiv a b ↔ a.list.Perm b.list :=
  (List.perm_ext_iff_of_nodup a.nodup b.nodup).symm

/-! ### Building packs -/

/-- The set of signatures occurring in a list. -/
def ofList [DecidableEq T] (l : List (Sig T)) : Sigs T :=
  ⟨dedup l, nodup_dedup l⟩

theorem mem_ofList [DecidableEq T] {l : List (Sig T)} {s : Sig T} :
    s ∈ (ofList l).list ↔ s ∈ l :=
  mem_dedup

/-- The empty pack, `completion_signatures<>`. -/
def empty : Sigs T := ⟨[], List.nodup_nil⟩

/-- Union (`concat-completion-signatures`): repeated signatures collapse. -/
def union [DecidableEq T] (a b : Sigs T) : Sigs T :=
  ofList (a.list ++ b.list)

theorem mem_union [DecidableEq T] {a b : Sigs T} {s : Sig T} :
    s ∈ (union a b).list ↔ s ∈ a.list ∨ s ∈ b.list := by
  unfold union
  rw [mem_ofList, List.mem_append]

theorem Equiv.union [DecidableEq T] {a a' b b' : Sigs T} (h₁ : Equiv a a')
    (h₂ : Equiv b b') : Equiv (union a b) (union a' b') := by
  intro s
  rw [mem_union, mem_union, h₁ s, h₂ s]

theorem union_comm [DecidableEq T] (a b : Sigs T) :
    Equiv (union a b) (union b a) := by
  intro s
  rw [mem_union, mem_union]
  exact or_comm

theorem union_assoc [DecidableEq T] (a b c : Sigs T) :
    Equiv (union (union a b) c) (union a (union b c)) := by
  intro s
  rw [mem_union, mem_union, mem_union, mem_union]
  exact or_assoc

theorem union_self [DecidableEq T] (a : Sigs T) : Equiv (union a a) a := by
  intro s
  rw [mem_union]
  exact or_self_iff

theorem empty_union [DecidableEq T] (a : Sigs T) :
    Equiv (union empty a) a := by
  intro s
  rw [mem_union]
  simp [empty]

/-! ### The gather helpers (`gather-signatures`)

`value_types_of_t`, `error_types_of_t` and `sends_stopped` reduce to these
three projections. Because a pack has no repeated signatures, the lists they
produce have no repeated entries either (`nodup_valueTypes`,
`nodup_errorTypes`). -/

/-- The argument lists of the `set_value_t` signatures. -/
def valueTypes (sigs : Sigs T) : List (List T) :=
  sigs.list.filterMap Completion.value?

/-- The types of the `set_error_t` signatures. -/
def errorTypes (sigs : Sigs T) : List T :=
  sigs.list.filterMap Completion.error?

/-- `sends_stopped`. -/
def sendsStopped (sigs : Sigs T) : Bool :=
  sigs.list.any Completion.isStopped

theorem mem_filterMap_value {l : List (Sig T)} {ts : List T} :
    ts ∈ l.filterMap Completion.value? ↔ Completion.value ts ∈ l := by
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨s, hs, h⟩
    cases s with
    | value ts' =>
      simp [Completion.value?] at h
      subst h
      exact hs
    | error e => simp [Completion.value?] at h
    | stopped => simp [Completion.value?] at h
  · intro h
    exact ⟨_, h, rfl⟩

theorem mem_filterMap_error {l : List (Sig T)} {e : T} :
    e ∈ l.filterMap Completion.error? ↔ Completion.error e ∈ l := by
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨s, hs, h⟩
    cases s with
    | value ts => simp [Completion.error?] at h
    | error e' =>
      simp [Completion.error?] at h
      subst h
      exact hs
    | stopped => simp [Completion.error?] at h
  · intro h
    exact ⟨_, h, rfl⟩

theorem mem_valueTypes {sigs : Sigs T} {ts : List T} :
    ts ∈ valueTypes sigs ↔ Completion.value ts ∈ sigs.list :=
  mem_filterMap_value

theorem mem_errorTypes {sigs : Sigs T} {e : T} :
    e ∈ errorTypes sigs ↔ Completion.error e ∈ sigs.list :=
  mem_filterMap_error

theorem sendsStopped_iff {sigs : Sigs T} :
    sendsStopped sigs = true ↔ Completion.stopped ∈ sigs.list := by
  unfold sendsStopped
  rw [List.any_eq_true]
  constructor
  · rintro ⟨s, hs, h⟩
    cases s with
    | value ts => simp [Completion.isStopped] at h
    | error e => simp [Completion.isStopped] at h
    | stopped => exact hs
  · intro h
    exact ⟨_, h, rfl⟩

/-- A set of signatures has no repeated value argument lists. -/
theorem nodup_valueTypes (sigs : Sigs T) : (valueTypes sigs).Nodup := by
  unfold valueTypes
  have key : ∀ l : List (Sig T), l.Nodup →
      (l.filterMap Completion.value?).Nodup := by
    intro l
    induction l with
    | nil => intro _; exact List.nodup_nil
    | cons s l ih =>
      intro h
      obtain ⟨hs, hl⟩ := List.nodup_cons.1 h
      have ih' := ih hl
      cases s with
      | value ts =>
        show (ts :: l.filterMap Completion.value?).Nodup
        exact List.nodup_cons.2
          ⟨fun hm => hs (mem_filterMap_value.1 hm), ih'⟩
      | error e =>
        show (l.filterMap Completion.value?).Nodup
        exact ih'
      | stopped =>
        show (l.filterMap Completion.value?).Nodup
        exact ih'
  exact key sigs.list sigs.nodup

/-- A set of signatures has no repeated error types. -/
theorem nodup_errorTypes (sigs : Sigs T) : (errorTypes sigs).Nodup := by
  unfold errorTypes
  have key : ∀ l : List (Sig T), l.Nodup →
      (l.filterMap Completion.error?).Nodup := by
    intro l
    induction l with
    | nil => intro _; exact List.nodup_nil
    | cons s l ih =>
      intro h
      obtain ⟨hs, hl⟩ := List.nodup_cons.1 h
      have ih' := ih hl
      cases s with
      | value ts =>
        show (l.filterMap Completion.error?).Nodup
        exact ih'
      | error e =>
        show (e :: l.filterMap Completion.error?).Nodup
        exact List.nodup_cons.2
          ⟨fun hm => hs (mem_filterMap_error.1 hm), ih'⟩
      | stopped =>
        show (l.filterMap Completion.error?).Nodup
        exact ih'
  exact key sigs.list sigs.nodup

/-- Equivalent packs agree on which value argument lists occur. -/
theorem Equiv.valueTypes {a b : Sigs T} (h : Equiv a b) (ts : List T) :
    ts ∈ valueTypes a ↔ ts ∈ valueTypes b := by
  rw [mem_valueTypes, mem_valueTypes]
  exact h _

theorem Equiv.errorTypes {a b : Sigs T} (h : Equiv a b) (e : T) :
    e ∈ errorTypes a ↔ e ∈ errorTypes b := by
  rw [mem_errorTypes, mem_errorTypes]
  exact h _

theorem Equiv.sendsStopped {a b : Sigs T} (h : Equiv a b) :
    sendsStopped a = sendsStopped b := by
  apply Bool.eq_iff_iff.2
  rw [sendsStopped_iff, sendsStopped_iff]
  exact h _

/-- Gathering from a union is the union of what is gathered, as sets. -/
theorem valueTypes_union [DecidableEq T] (a b : Sigs T) (ts : List T) :
    ts ∈ valueTypes (union a b) ↔ ts ∈ valueTypes a ∨ ts ∈ valueTypes b := by
  rw [mem_valueTypes, mem_valueTypes, mem_valueTypes, mem_union]

theorem errorTypes_union [DecidableEq T] (a b : Sigs T) (e : T) :
    e ∈ errorTypes (union a b) ↔ e ∈ errorTypes a ∨ e ∈ errorTypes b := by
  rw [mem_errorTypes, mem_errorTypes, mem_errorTypes, mem_union]

theorem sendsStopped_union [DecidableEq T] (a b : Sigs T) :
    sendsStopped (union a b) = (sendsStopped a || sendsStopped b) := by
  apply Bool.eq_iff_iff.2
  rw [sendsStopped_iff, Bool.or_eq_true, sendsStopped_iff, sendsStopped_iff,
    mem_union]

/-! ### Transformation (`transform_completion_signatures`)

Each signature is replaced by a pack and the results are united. Replacing by
exactly one signature is the special case `fun s => singleton (h s)`; a
signature that can be replaced by several or none (as `then`'s value signature
can become a value or an error) is the general case. -/

/-- The one-element pack. -/
def singleton (s : Sig T) : Sigs T := ⟨[s], List.nodup_cons.2 ⟨List.not_mem_nil, List.nodup_nil⟩⟩

/-- Replace every signature in `sigs` by the pack `G s`, and unite. -/
def flatMap [DecidableEq U] (G : Sig T → Sigs U) (sigs : Sigs T) : Sigs U :=
  ofList (sigs.list.flatMap fun s => (G s).list)

theorem mem_flatMap [DecidableEq U] {G : Sig T → Sigs U} {sigs : Sigs T}
    {s' : Sig U} :
    s' ∈ (flatMap G sigs).list ↔ ∃ s, s ∈ sigs.list ∧ s' ∈ (G s).list := by
  unfold flatMap
  rw [mem_ofList, List.mem_flatMap]

theorem Equiv.flatMap [DecidableEq U] {a b : Sigs T} (h : Equiv a b)
    (G : Sig T → Sigs U) : Equiv (flatMap G a) (flatMap G b) := by
  intro s'
  rw [mem_flatMap, mem_flatMap]
  constructor
  · rintro ⟨s, hs, h'⟩
    exact ⟨s, (h s).1 hs, h'⟩
  · rintro ⟨s, hs, h'⟩
    exact ⟨s, (h s).2 hs, h'⟩

theorem flatMap_union [DecidableEq T] [DecidableEq U] (a b : Sigs T)
    (G : Sig T → Sigs U) :
    Equiv (flatMap G (union a b)) (union (flatMap G a) (flatMap G b)) := by
  intro s'
  rw [mem_flatMap, mem_union, mem_flatMap, mem_flatMap]
  constructor
  · rintro ⟨s, hs, h'⟩
    rcases mem_union.1 hs with hs | hs
    · exact Or.inl ⟨s, hs, h'⟩
    · exact Or.inr ⟨s, hs, h'⟩
  · rintro (⟨s, hs, h'⟩ | ⟨s, hs, h'⟩)
    · exact ⟨s, mem_union.2 (Or.inl hs), h'⟩
    · exact ⟨s, mem_union.2 (Or.inr hs), h'⟩

end Sigs

/-! ### Signatures describe behaviors -/

variable {T U : Type}

/-- Every completion the behavior can send has a shape in `sigs`. This is the
requirement that a sender's potentially evaluated completions match one of its
advertised signatures. -/
def Allowed (sigs : Sigs T) (B : List (Event (Sig T)) → Prop) : Prop :=
  ∀ tr, B tr → ∀ c, Event.complete c ∈ tr → c ∈ sigs.list

/-- A completion in a transformed trace comes from a completion in the
original trace. -/
theorem mem_mapTrace {C D : Type} {g : C → D} {tr : List (Event C)} {c : D}
    (h : Event.complete c ∈ mapTrace g tr) :
    ∃ c₀, Event.complete c₀ ∈ tr ∧ g c₀ = c := by
  obtain ⟨e, he, hec⟩ := List.mem_map.1 h
  cases e with
  | start => simp [Event.map] at hec
  | complete c₀ =>
    simp [Event.map] at hec
    exact ⟨c₀, he, hec⟩

theorem Allowed.of_equiv {a b : Sigs T} {B : List (Event (Sig T)) → Prop}
    (h : Allowed a B) (he : Sigs.Equiv a b) : Allowed b B :=
  fun tr hb c hc => (he c).1 (h tr hb c hc)

/-- **Transport.** If `B` is allowed by `sigs`, then transforming each of its
completions with `h` is allowed by `sigs` with each signature replaced by any
pack that contains the image of that signature. -/
theorem Allowed.map [DecidableEq U] {sigs : Sigs T}
    {B : List (Event (Sig T)) → Prop} {h : Sig T → Sig U}
    {G : Sig T → Sigs U} (hG : ∀ s, h s ∈ (G s).list)
    (ha : Allowed sigs B) :
    Allowed (Sigs.flatMap G sigs) (Behavior.map h B) := by
  rintro _ ⟨tr, hb, rfl⟩ c hc
  obtain ⟨c₀, hc₀, rfl⟩ := mem_mapTrace hc
  exact Sigs.mem_flatMap.2 ⟨c₀, ha tr hb c₀ hc₀, hG c₀⟩

end StdExec
