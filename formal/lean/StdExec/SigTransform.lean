import StdExec.Transform
import StdExec.AlgoSigs

/-!
# Completion signatures and `transform_sender`

Joins `AlgoSigs.lean` to `Transform.lean`. Models how `transform_sender`
enters `[exec.connect]`/2 and /6, `[exec.getcomplsigs]`/1 and /3, and
`[exec.snd.expos]`/47.

`AlgoSigs.lean` treats a sender as its own operation. In the draft a sender
is transformed first, in three places:

* `connect(sndr, rcvr)` connects `transform_sender(sndr, get_env(rcvr))`.
* `get_completion_signatures<Sndr, Env>()` asks `NewSndr`, the type of
  `transform_sender(declval<Sndr>(), declval<Env>())`. Without an
  environment it asks `Sndr` itself.
* For a sender made by `make-sender`, the answer is the signatures of the
  operation `connect_result_t<Sndr, Rcvr>`, and that `connect` transforms
  again.

A `TSpec` adds to a `TransformSpec` what `AlgoSigs.lean` knows about each
sender type: its `check-types`, and `own`, the completion operations of the
sender connected as it is, without a transformation (`none` if that cannot
be done). `tr e s` is the result of `transform_sender` for `s` in `e`;
`TSpec.Total` says that it is.

## Baseline

As `AlgoSigs.lean`: cplusplus/sender-receiver#360 and #361. Where the draft
gives no answer because the operation of paragraph 47 cannot be formed, the
model says ill-formed.

## Results

* **When the transformation can be ignored.** If each step of
  `transform_sender` gives a sender with the same completion operations in
  that environment, the operation that `connect` makes has the operations of
  the sender as written (`TSpec.connectOps_of_preserving`). That is the case
  `AlgoSigs.lean` models.
* **The signatures describe the sender transformed twice.** With an
  environment, `get_completion_signatures` transforms, and the operation of
  paragraph 47 transforms again; `connect` transforms once. They agree when
  `transform_sender` is idempotent on the sender (`TSpec.getSigs_connect`),
  which holds when the set-value pass leaves its result alone
  (`TSpec.idem`). They need not otherwise: for the two-pass example of
  `Transform.lean` the signatures are those of a sender that `connect` never
  makes (`exTwice_sigs`, `exTwice_connect`).
* **A lowered algorithm is asked before it is lowered.** Without an
  environment nothing is transformed, so `check-types` is the default one,
  which looks at the children only.
  - `exOn_nd`: `on(sch, just())` passes it, so it is not a dependent sender.
    Its signatures are then those of the operation in `env<>`, where there
    is no scheduler to return to and the lowering is *`not-a-sender`*. There
    is no such operation. So `dependent_sender<Sndr> || sender_in<Sndr>`,
    which *`make-sender`* mandates, is false for it.
  - `exOn_wd`: with an environment that has a start scheduler it is fine.
  - `exOnFix_nd`: with a `check-types` that requires an environment, as
    `read_env` has, it is a dependent sender.
* **A customization can change the signatures.** `exPar_not_sup`: a domain
  that replaces a sender with one that sends other values breaks the
  superset rule, since without an environment the sender as written is
  asked. This is the first case of #360, and what #389 reports for the
  parallel scheduler's `bulk`.

## Limits

* Sender types are opaque: `own` is given, not computed from children. The
  children of an adaptor are transformed when the adaptor connects them, and
  `AlgoSigs.lean` composes over that (`TSpec.toSt`).
* "The same completion operations" is equality here, not `MATCHING-SIG`.
-/

namespace StdExec
namespace CS

/-- A `TransformSpec` with what each sender type's signatures need. -/
structure TSpec (S D E T : Type) where
  w : TransformSpec S D E
  /-- `impls-for<tag_of_t<S>>::check-types<S, Env...>()`. -/
  check : S → Option E → Check
  /-- The completion operations of `s.connect(rcvr)`, the member, for a
  receiver whose environment is `e`: the sender as it is. -/
  own : S → E → Option (List (Op T))
  /-- `env<>`. -/
  env0 : E

section Join

variable {S D E T : Type} [DecidableEq D] (k : TSpec S D E T)
  (tr : E → S → S)

/-- `tr e s` is `transform_sender(s, e)`. -/
def TSpec.Total : Prop := ∀ e s, k.w.Transforms e s (tr e s)

/-- **`[exec.connect]`.** The completion operations of `connect(s, rcvr)`:
those of the transformed sender. -/
def TSpec.connectOps (s : S) (e : E) : Option (List (Op T)) :=
  k.own (tr e s) e

/-- Signatures from operations; no operation, no answer. -/
def ansOf : Option (List (Op T)) → Ans T
  | some ops => .sigs ops
  | none => .ill

/-- **`[exec.snd.expos]`/47-49.** The member `get_completion_signatures` of a
sender made by `make-sender`. -/
def TSpec.member (s : S) : Option E → Ans T
  | none =>
    match k.check s none with
    | .ok => ansOf (k.connectOps tr s k.env0)
    | .dependent => .dependent
    | .fails => .ill
  | some e =>
    match k.check s (some e) with
    | .ok => ansOf (k.connectOps tr s e)
    | _ => .ill

/-- **`[exec.getcomplsigs]`/3.** With an environment, the transformed sender
is asked. -/
def TSpec.getSigs (s : S) : Option E → Ans T
  | none => k.member tr s none
  | some e => k.member tr (tr e s) (some e)

/-- The sender as `AlgoSigs.lean` sees a child. -/
def TSpec.toSt (s : S) : St E T where
  nd := k.getSigs tr s none
  wd e :=
    match k.getSigs tr s (some e) with
    | .sigs ops => some ops
    | _ => none

variable {k tr}

/-- If the set-value pass leaves the result of `transform_sender` alone,
transforming it again changes nothing. -/
theorem TSpec.idem (ht : k.Total tr) {e : E} {s : S}
    (hv : k.w.step .setValue (tr e s) e = tr e s) :
    tr e (tr e s) = tr e s :=
  (((ht e s).again hv).unique (ht e (tr e s))).symm

omit [DecidableEq D] in
/-- **Where `transform_sender` is idempotent, the signatures describe the
operation that `connect` makes.** -/
theorem TSpec.getSigs_connect {s : S} {e : E} {ops : List (Op T)}
    (hi : tr e (tr e s) = tr e s)
    (h : k.getSigs tr s (some e) = .sigs ops) :
    k.connectOps tr s e = some ops := by
  unfold TSpec.getSigs TSpec.member TSpec.connectOps at h
  simp only [hi] at h
  unfold TSpec.connectOps
  cases hc : k.check (tr e s) (some e) <;> rw [hc] at h <;> simp at h
  cases ho : k.own (tr e s) e with
  | none => rw [ho] at h; simp [ansOf] at h
  | some o =>
    rw [ho] at h
    simp only [ansOf, Ans.sigs.injEq] at h
    rw [h]

/-- A pass keeps the completion operations if each of its steps does. -/
theorem TSpec.recurse_own {e : E}
    (hp : ∀ p s, k.own (k.w.step p s e) e = k.own s e) {p : Pass} {s r : S}
    (h : k.w.Recurse p e s r) : k.own r e = k.own s e := by
  induction h with
  | stop _ => rfl
  | next _ _ ih => exact ih.trans (hp _ _)

/-- **When the transformation can be ignored.** If every step keeps the
completion operations, `connect` makes an operation with those of the sender
as written. -/
theorem TSpec.connectOps_of_preserving (ht : k.Total tr) {e : E}
    (hp : ∀ p s, k.own (k.w.step p s e) e = k.own s e) (s : S) :
    k.connectOps tr s e = k.own s e := by
  obtain ⟨t, h₁, h₂⟩ := ht e s
  exact (TSpec.recurse_own hp h₂).trans (TSpec.recurse_own hp h₁)

end Join

/-! ### The signatures of a sender transformed twice

The two-pass example of `Transform.lean`: `transform_sender` takes `a` to
`b`, and `b` to `c`. -/

/-- Each sender type has its own value type. -/
def exTwice : TSpec Snd3 Bool Unit Ty where
  w := twoPass
  check := fun _ _ => .ok
  own := fun s _ =>
    match s with
    | .a => some [.value [⟨.int, .val⟩]]
    | .b => some [.value [⟨.never, .val⟩]]
    | .c => some [.value [⟨.inplace, .val⟩]]
  env0 := ()

def exTwiceTr : Unit → Snd3 → Snd3
  | _, .a => .b
  | _, _ => .c

theorem exTwice_total : exTwice.Total exTwiceTr := by
  intro e s
  cases s
  · exact twoPass_first
  · exact twoPass_second
  · exact ⟨.c, .stop rfl, .stop rfl⟩

/-- `connect(a, rcvr)` makes the operation of `b`. -/
theorem exTwice_connect :
    exTwice.connectOps exTwiceTr .a () = some [.value [⟨.never, .val⟩]] :=
  rfl

/-- **Its signatures are those of `c`**, which `connect` never makes. -/
theorem exTwice_sigs :
    exTwice.getSigs exTwiceTr .a (some ()) =
      .sigs [.value [⟨.inplace, .val⟩]] :=
  rfl

/-! ### `on(sch, just())`

Environments are `Bool`: whether there is a start scheduler. `env<>` has
none. -/

inductive OnS where
  /-- `on(sch, just())`. -/
  | on
  /-- `continues_on(starts_on(sch, just()), orig_sch)`. -/
  | lowered
  /-- The same over *`not-a-scheduler`*, whose schedule-sender is
  *`not-a-sender`*. -/
  | noSched
  deriving DecidableEq

/-- `on` lowers in the set-value pass, to a sender that depends on whether
the environment has a start scheduler. `check` is `on`'s `check-types`: the
drafted one is the default, which asks the child `just()` and passes. -/
def exOn (check : Option Bool → Check) : TSpec OnS Bool Bool Ty where
  w :=
    { domTransform := fun _ _ _ _ => none
      algTransform := fun p s e =>
        match p, s with
        | .setValue, .on => some (if e then .lowered else .noSched)
        | _, _ => none
      complDomain := fun _ _ => none
      startDomain := fun _ => .tag false
      defaultDomain := false }
  check := fun s e? =>
    match s with
    | .on => check e?
    | .lowered => .ok
    | .noSched => .fails
  own := fun s _ =>
    match s with
    | .lowered => some [.value [], .error ⟨.exn, .rref⟩, .stopped]
    | _ => none
  env0 := false

def exOnTr : Bool → OnS → OnS
  | e, .on => if e then .lowered else .noSched
  | _, s => s

theorem exOn_total (check : Option Bool → Check) :
    (exOn check).Total exOnTr := by
  intro e s
  cases s
  · cases e
    · exact ⟨.noSched,
        .next (by show OnS.noSched ≠ OnS.on; decide) (.stop rfl), .stop rfl⟩
    · exact ⟨.lowered,
        .next (by show OnS.lowered ≠ OnS.on; decide) (.stop rfl), .stop rfl⟩
  · exact ⟨.lowered, .stop rfl, .stop rfl⟩
  · exact ⟨.noSched, .stop rfl, .stop rfl⟩

/-- **As drafted, `on(sch, just())` is not a dependent sender, and has no
signatures without an environment.** -/
theorem exOn_nd :
    (exOn fun _ => .ok).getSigs exOnTr .on none = .ill :=
  rfl

/-- With a start scheduler in the environment it is fine. -/
theorem exOn_wd :
    (exOn fun _ => .ok).getSigs exOnTr .on (some true) =
      .sigs [.value [], .error ⟨.exn, .rref⟩, .stopped] :=
  rfl

/-- A `check-types` that takes exactly one environment, as `read_env`'s
does. -/
def onCheckFix : Option Bool → Check
  | none => .dependent
  | some _ => .ok

/-- With it, `on(sch, just())` is a dependent sender. -/
theorem exOnFix_nd :
    (exOn onCheckFix).getSigs exOnTr .on none = .dependent :=
  rfl

theorem exOnFix_wd :
    (exOn onCheckFix).getSigs exOnTr .on (some true) =
      .sigs [.value [], .error ⟨.exn, .rref⟩, .stopped] :=
  rfl

/-! ### A customization that changes the signatures

Environments are `Bool`: whether the start domain is the customizing one
(`true`). -/

inductive ParS where
  /-- The algorithm as written. It sends an `int`. -/
  | algo
  /-- The domain's replacement. It sends nothing. -/
  | repl
  deriving DecidableEq

def exPar : TSpec ParS Bool Bool Ty where
  w :=
    { domTransform := fun d p s _ =>
        match d, p, s with
        | true, .start, .algo => some .repl
        | _, _, _ => none
      algTransform := fun _ _ _ => none
      complDomain := fun _ _ => none
      startDomain := fun e => .tag e
      defaultDomain := false }
  check := fun _ _ => .ok
  own := fun s _ =>
    match s with
    | .algo => some [.value [⟨.int, .rref⟩]]
    | .repl => some [.value []]
  env0 := false

def exParTr : Bool → ParS → ParS
  | true, .algo => .repl
  | _, s => s

theorem exPar_total : exPar.Total exParTr := by
  intro e s
  cases e <;> cases s
  · exact ⟨.algo, .stop rfl, .stop rfl⟩
  · exact ⟨.repl, .stop rfl, .stop rfl⟩
  · exact ⟨.algo, .stop rfl, .next (by decide) (.stop rfl)⟩
  · exact ⟨.repl, .stop rfl, .stop rfl⟩

/-- **The replacement breaks the superset rule**: without an environment the
sender as written is asked, and with the customizing one the replacement. -/
theorem exPar_not_sup : ¬(exPar.toSt exParTr .algo).Sup := by
  intro h
  obtain ⟨opsE, he, hs⟩ := h [.value [⟨.int, .rref⟩]] rfl true
  have : opsE = [.value []] := by
    injection he with he
    exact he.symm
  subst this
  revert hs
  decide

end CS
end StdExec
