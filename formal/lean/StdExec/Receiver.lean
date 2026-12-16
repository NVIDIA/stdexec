import StdExec.Signatures
import StdExec.Env

/-!
# Receivers  (models `[exec.recv.concepts]`, `[exec.async.ops]`)

A receiver is three completion handlers and an environment. The environment
has a value (`env`) and a type (`envType`); only the type can affect a
sender's completion signatures. At the level of
this model, where a completion is identified with its shape, what matters
about the handlers is *which completions the receiver can be invoked with*:
`accepts c` says that the completion operation `c` on this receiver is
well-formed.

* `receiverOf r sigs` is the `receiver-of<Rcvr, Sigs>` concept: the receiver
  accepts every signature in the set.
* `Delivers r B` says that an operation state with behavior `B` only ever
  invokes `r` with completions that `r` accepts.
* `adapt` is the receiver an adaptor connects its child to: it transforms the
  child's completion and passes it to the adaptor's own receiver, and its
  environment is `FWD-ENV` of that receiver's environment
  (`[exec.adapt.general]`).

Not modeled: movability, `receiver_concept`, and receiver inlining
(`inlinable_receiver`), which concern object lifetime and layout.
-/

namespace StdExec

/-- The behavior of an operation state: the traces it can exhibit at the
boundary with its receiver, with completions identified with their shapes. -/
abbrev Behavior (T : Type) := List (Event (Sig T)) → Prop

/-- A receiver: an environment, and the completions it can be invoked with. -/
structure Receiver (E Q : Type) (β : Q → Type) (T : Type) where
  /-- `env_of_t<Rcvr>`: the type of the receiver's environment. This, not the
  environment's value, is what completion signatures can depend on. -/
  envType : E
  /-- `get_env(rcvr)`: the environment's value. -/
  env : Env Q β
  /-- Whether the completion operation with this shape is well-formed. -/
  accepts : Sig T → Bool

namespace Receiver

variable {E Q Ty : Type} {β : Q → Type} {T U : Type}

/-- `receiver-of<Rcvr, Sigs>`: every signature is a valid completion for the
receiver. -/
def receiverOf (r : Receiver E Q β T) (sigs : Sigs T) : Bool :=
  sigs.list.all r.accepts

theorem receiverOf_iff {r : Receiver E Q β T} {sigs : Sigs T} :
    r.receiverOf sigs = true ↔ ∀ s, s ∈ sigs.list → r.accepts s = true := by
  unfold receiverOf
  rw [List.all_eq_true]

/-- A receiver that handles a set handles any set equivalent to it. -/
theorem receiverOf_of_equiv {r : Receiver E Q β T} {a b : Sigs T}
    (h : r.receiverOf a = true) (he : Sigs.Equiv a b) :
    r.receiverOf b = true := by
  rw [receiverOf_iff] at h ⊢
  exact fun s hs => h s ((he s).2 hs)

/-- A receiver handles a union exactly when it handles both parts. -/
theorem receiverOf_union [DecidableEq T] {r : Receiver E Q β T}
    {a b : Sigs T} :
    r.receiverOf (Sigs.union a b) = true ↔
      r.receiverOf a = true ∧ r.receiverOf b = true := by
  simp only [receiverOf_iff, Sigs.mem_union]
  constructor
  · intro h
    exact ⟨fun s hs => h s (Or.inl hs), fun s hs => h s (Or.inr hs)⟩
  · rintro ⟨ha, hb⟩ s (hs | hs)
    · exact ha s hs
    · exact hb s hs

/-! ### What an operation delivers to its receiver -/

/-- The operation only invokes the receiver with completions it accepts. -/
def Delivers (r : Receiver E Q β T) (B : Behavior T) : Prop :=
  ∀ tr, B tr → ∀ c, Event.complete c ∈ tr → r.accepts c = true

/-- If every completion of the operation is one of `sigs`, and the receiver
handles `sigs`, the receiver is only invoked with completions it accepts. -/
theorem Delivers.of_allowed {r : Receiver E Q β T} {sigs : Sigs T}
    {B : Behavior T} (ha : Allowed sigs B) (hr : r.receiverOf sigs = true) :
    r.Delivers B :=
  fun tr hb c hc => receiverOf_iff.1 hr c (ha tr hb c hc)

/-! ### The receiver an adaptor gives its child -/

/-- The receiver that transforms a completion with `h` and passes it on to
`r`. Its environment is `FWD-ENV(get_env(r))`, of type
`FWD-ENV-T(env_of_t<R>)`. -/
def adapt (ty : EnvTypes E Q Ty) (h : Sig T → Sig U) (r : Receiver E Q β U) :
    Receiver E Q β T where
  envType := ty.fwd r.envType
  env := Env.fwd ty.forwarding r.env
  accepts := fun c => r.accepts (h c)

/-- The receiver's environment value has the receiver's environment type:
it answers the queries its type says, with answers of the types it says.
`typeOf q v` is the type of the answer `v` to `q`. -/
def WellTyped (ty : EnvTypes E Q Ty) (typeOf : ∀ q, β q → Ty)
    (r : Receiver E Q β T) : Prop :=
  Env.shapeOf typeOf r.env = ty.shape r.envType

/-- Adapting a well-typed receiver gives a well-typed receiver. -/
theorem WellTyped.adapt {ty : EnvTypes E Q Ty} {typeOf : ∀ q, β q → Ty}
    {r : Receiver E Q β U} (hw : r.WellTyped ty typeOf) (h : Sig T → Sig U) :
    (Receiver.adapt ty h r).WellTyped ty typeOf := by
  unfold WellTyped at hw ⊢
  show Env.shapeOf typeOf (Env.fwd ty.forwarding r.env) =
    ty.shape (ty.fwd r.envType)
  rw [Env.shapeOf_fwd, ty.shape_fwd, hw]

/-- A child's forwarding, defaulted query (such as `get_stop_token`) sees what
the parent's receiver provides. -/
theorem adapt_queryD (ty : EnvTypes E Q Ty) (h : Sig T → Sig U)
    (r : Receiver E Q β U) {q : Q} (d : β q) (hq : ty.forwarding q = true) :
    (adapt ty h r).env.queryD q d = r.env.queryD q d :=
  Env.queryD_fwd ty.forwarding r.env d hq

/-- **The child can be connected to the adapted receiver.** If the outer
receiver handles the transformed signatures, the adapted receiver handles the
child's signatures. -/
theorem receiverOf_adapt [DecidableEq U] (ty : EnvTypes E Q Ty)
    {h : Sig T → Sig U}
    {G : Sig T → Sigs U} {r : Receiver E Q β U} {sigs : Sigs T}
    (hG : ∀ s, h s ∈ (G s).list)
    (hr : r.receiverOf (Sigs.flatMap G sigs) = true) :
    (adapt ty h r).receiverOf sigs = true := by
  rw [receiverOf_iff] at hr ⊢
  intro s hs
  exact hr (h s) (Sigs.mem_flatMap.2 ⟨s, hs, hG s⟩)

/-- If the child only invokes the adapted receiver with completions it
accepts, the adaptor's operation only invokes the outer receiver with
completions *it* accepts. -/
theorem Delivers.map {ty : EnvTypes E Q Ty} {h : Sig T → Sig U}
    {r : Receiver E Q β U} {B : Behavior T}
    (hd : (adapt ty h r).Delivers B) : r.Delivers (Behavior.map h B) := by
  rintro _ ⟨tr, hb, rfl⟩ c hc
  obtain ⟨c₀, hc₀, rfl⟩ := mem_mapTrace hc
  exact hd tr hb c₀ hc₀

end Receiver

end StdExec
