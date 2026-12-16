import StdExec.Sender
import StdExec.Receiver

/-!
# `connect`  (models `[exec.connect]`, `[exec.snd.concepts]`)

Connecting a sender to a receiver creates an asynchronous operation, whose
operation state we model by its behavior. `connect(sndr, rcvr)`:

1. transforms the sender with the receiver's environment
   (`transform_sender(sndr, get_env(rcvr))`); the type of the result depends
   only on the environment's type;
2. uses the transformed sender's `connect` member if that is well-formed;
3. otherwise treats the transformed sender as an awaitable;
4. and mandates `sender_in<Sndr, env_of_t<Rcvr>>` and
   `receiver-of<Rcvr, completion_signatures_of_t<Sndr, env_of_t<Rcvr>>>`.

`ConnectSpec` extends `SenderSpec` with the two ways of producing an operation
state. `connect` returns `none` when the expression is ill-formed, so
`SenderTo` (the `sender-to` concept) is "`connect` returns an operation".

What a sender must guarantee about the operation it produces is `Sound`: the
operation follows the operation-state protocol, and sends only completions
named by the sender's signatures for the receiver's environment. Under that
requirement, `connect_safe` is the type-safety theorem: the receiver gets no
completion unless the operation is started, exactly one if it is, and never
one it has no handler for.
-/

namespace StdExec

variable {S E Q T : Type} {β : Q → Type}

/-- A receiver that handles the larger set handles the narrower one. -/
theorem Receiver.receiverOf_of_narrows {r : Receiver E Q β T} {a b : Sigs T}
    (h : r.receiverOf a = true) (hn : b.Narrows a) :
    r.receiverOf b = true := by
  rw [Receiver.receiverOf_iff] at h ⊢
  exact fun s hs => h s (hn.subset s hs)

/-- A family of sender types together with how they connect. -/
structure ConnectSpec (S E Q : Type) (β : Q → Type) (T : Type)
    extends SenderSpec S E T where
  /-- The sender's `connect` member, if the call is well-formed: the behavior
  of the resulting operation state. -/
  connectMember : S → Receiver E Q β T → Option (Behavior T)
  /-- The behavior of the operation state that `connect-awaitable` makes. -/
  connectAwaitable : S → Receiver E Q β T → Behavior T

namespace ConnectSpec

variable (w : ConnectSpec S E Q β T)

/-- The expression `connect(sndr, rcvr)` is equivalent to, before its
mandates: the transformed sender's member, else `connect-awaitable`, which
requires the receiver to handle the awaitable's signatures. -/
def connectExpr (s : S) (r : Receiver E Q β T) : Option (Behavior T) :=
  match w.connectMember (w.transform s r.envType) r with
  | some op => some op
  | none =>
    match w.awaitResult (w.transform s r.envType) (some r.envType) with
    | some v =>
      if r.receiverOf (awaitSigs w.exceptionPtr v) then
        some (w.connectAwaitable (w.transform s r.envType) r)
      else none
    | none => none

/-- `connect(sndr, rcvr)`: `none` if ill-formed. -/
def connect (s : S) (r : Receiver E Q β T) : Option (Behavior T) :=
  match w.toSenderSpec.getSigs s (some r.envType) with
  | .sigs sigs => if r.receiverOf sigs then w.connectExpr s r else none
  | _ => none

/-- `sender-to<Sndr, Rcvr>`. -/
def SenderTo (s : S) (r : Receiver E Q β T) : Prop :=
  ∃ op, w.connect s r = some op

/-- The requirement on senders: the operation produced by `connect` follows
the operation-state protocol, and every completion it sends is one of the
sender's signatures for the receiver's environment. -/
def Sound : Prop :=
  ∀ s r op sigs, w.connect s r = some op →
    w.toSenderSpec.getSigs s (some r.envType) = .sigs sigs →
    Conforms op ∧ Allowed sigs op

variable {w}

/-- A well-formed `connect` satisfies its mandates. -/
theorem connect_eq_some {s : S} {r : Receiver E Q β T} {op : Behavior T}
    (h : w.connect s r = some op) :
    ∃ sigs, w.toSenderSpec.getSigs s (some r.envType) = .sigs sigs ∧
      r.receiverOf sigs = true ∧ w.connectExpr s r = some op := by
  unfold connect at h
  split at h
  · rename_i sigs hg
    split at h
    · rename_i hr
      exact ⟨sigs, hg, hr, h⟩
    · cases h
  · cases h

/-- `sender-to<Sndr, Rcvr>` implies `sender_in<Sndr, env_of_t<Rcvr>>`. -/
theorem SenderTo.senderIn {s : S} {r : Receiver E Q β T}
    (h : w.SenderTo s r) : w.toSenderSpec.SenderIn s (some r.envType) := by
  obtain ⟨op, hop⟩ := h
  obtain ⟨sigs, hg, _, _⟩ := connect_eq_some hop
  exact ⟨sigs, hg⟩

/-- **`connect` is type-safe.** The operation follows the protocol, and only
invokes the receiver with completions the receiver accepts. -/
theorem connect_safe {s : S} {r : Receiver E Q β T} {op : Behavior T}
    (hs : w.Sound) (h : w.connect s r = some op) :
    Conforms op ∧ r.Delivers op := by
  obtain ⟨sigs, hg, hr, _⟩ := connect_eq_some h
  obtain ⟨hc, ha⟩ := hs s r op sigs h hg
  exact ⟨hc, Receiver.Delivers.of_allowed ha hr⟩

/-- An operation that is never started sends its receiver nothing. -/
theorem connect_not_started {s : S} {r : Receiver E Q β T} {op : Behavior T}
    (hs : w.Sound) (h : w.connect s r = some op) {tr : List (Event (Sig T))}
    (hb : op tr) (hn : Event.start ∉ tr) (c : Sig T) :
    Event.complete c ∉ tr := by
  obtain ⟨⟨hsafe, _⟩, _⟩ := connect_safe hs h
  obtain ⟨p, hp⟩ := hsafe tr hb
  exact fun hc => hn (start_of_complete hp c hc)

/-- An operation that is started, run to the end, sends its receiver exactly
one completion, and it is one the receiver accepts. -/
theorem connect_started {s : S} {r : Receiver E Q β T} {op : Behavior T}
    (hs : w.Sound) (h : w.connect s r = some op) {tr : List (Event (Sig T))}
    (hb : op tr) (hne : tr ≠ [])
    (hmax : ∀ tr', op tr' → List.IsPrefix tr tr' → tr' = tr) :
    ∃ c, tr = [.start, .complete c] ∧ r.accepts c = true := by
  obtain ⟨⟨_, hl⟩, hd⟩ := connect_safe hs h
  obtain ⟨tr', hb', hpre, hc⟩ := hl tr hb hne
  have := hmax tr' hb' hpre
  subst this
  rcases run_idle hc with ⟨_, hp⟩ | ⟨_, hp⟩ | ⟨c, rfl, _⟩
  · cases hp
  · cases hp
  · exact ⟨c, rfl, hd _ hb c (by simp)⟩

/-- **Early checking is sound.** For a non-dependent sender, the signatures
computed without an environment describe what the sender does when connected
to any receiver: every completion it sends is among them. -/
theorem connect_allowed_none {s : S} {r : Receiver E Q β T} {op : Behavior T}
    {a : Sigs T} (hs : w.Sound) (hc : w.toSenderSpec.Consistent)
    (h : w.connect s r = some op)
    (ha : w.toSenderSpec.getSigs s none = .sigs a) : Allowed a op := by
  obtain ⟨b, hb, _, _⟩ := connect_eq_some h
  exact (hs s r op b h hb).2.of_narrows (hc s r.envType a b ha hb)

/-- **A non-dependent sender can be checked against a receiver early.** If
the receiver handles the signatures computed without an environment, then the
mandates of `connect` hold for that receiver's environment. -/
theorem mandates_of_nondependent {s : S} {r : Receiver E Q β T} {a : Sigs T}
    (ht : w.toSenderSpec.NonDependentTotal) (hc : w.toSenderSpec.Consistent)
    (ha : w.toSenderSpec.getSigs s none = .sigs a)
    (hr : r.receiverOf a = true) :
    ∃ b, w.toSenderSpec.getSigs s (some r.envType) = .sigs b ∧
      r.receiverOf b = true := by
  obtain ⟨b, hb, hn⟩ := ht.narrows hc ha r.envType
  exact ⟨b, hb, Receiver.receiverOf_of_narrows hr hn⟩

/-- **Only the environment's type matters, and only up to equivalence.**
Two receivers that accept the same completions and whose environment types
are equivalent satisfy the mandates of `connect` for the same signatures,
whatever their environments' values. -/
theorem mandates_of_equiv {ty : EnvTypes E Q T} {s : S}
    {r₁ r₂ : Receiver E Q β T} {sigs : Sigs T}
    (h : w.toSenderSpec.RespectsEnvEquiv ty)
    (he : ty.Equiv r₁.envType r₂.envType) (ha : r₁.accepts = r₂.accepts) :
    (w.toSenderSpec.getSigs s (some r₁.envType) = .sigs sigs ∧
        r₁.receiverOf sigs = true) ↔
      (w.toSenderSpec.getSigs s (some r₂.envType) = .sigs sigs ∧
        r₂.receiverOf sigs = true) := by
  rw [h s _ _ he]
  unfold Receiver.receiverOf
  rw [ha]

end ConnectSpec

end StdExec
