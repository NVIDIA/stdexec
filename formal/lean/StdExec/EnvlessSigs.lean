import StdExec.BoundarySigs

/-!
# `continues_on` and `when_all` without an environment

`AlgoSigs.lean` applies the fix of #395 to `then`, `upon_*` and `let_*`:
without an environment, a sender made by `make-sender` reports what it does
with its children's signatures without one, not what it does in `env<>`.
This module applies the same fix to `continues_on` and `when_all`, and to
`starts_on`, which lowers to both `let_value` and `continues_on`.

## Baseline

The draft as amended by the proposed resolutions of the issues already
filed. The ones this module leans on:

* #360: a non-dependent sender type-checks in every environment (`St.Sup`).
* #395: the fix itself.
* #396: `when_all` has a value completion only if every child has one
  (`waValueFix`).
* #405: what the `run_loop` and `task_scheduler` schedule-senders answer
  without an environment.

## What is shown

* **The fix preserves the superset rule** for `continues_on`
  (`St.continuesOnFix_sup`), `when_all` (`St.whenAllFix_sup`) and
  `starts_on` (`St.startsOnFix_sup`), whenever the children obey it.
* **The fix is needed once #405 is resolved.** With either answer #405
  offers, the schedule-sender obeys the superset rule. `continues_on` as
  drafted then does not (`exContDraft_not_sup`), and neither does `when_all`
  (`exWADraft_not_sup`): each reports what it does in `env<>`, where the
  stop token cannot be stopped.
* **Both answers to #405 work with the fix.** If the schedule-sender
  answers `set_value_t(), set_stopped_t()` without an environment, so does
  `continues_on` over it (`exContFix_nd`, `exContFix_sup`). If the
  schedule-sender is dependent, every adaptor over it is dependent
  (`exContDep_nd`, `exWADep_nd`, `exStartsOnDep_nd`), and the rule holds
  trivially. The difference is only how many senders are dependent.

## Not covered

`on` and `affine` lower to `continues_on` over a scheduler read from the
environment, so they are dependent senders (#398) and have nothing to report
without one.
-/

namespace StdExec
namespace CS

variable {T E : Type}

/-! ### Lists -/

theorem length_dedup_le_one {α : Type} [DecidableEq α] {l : List α} :
    (dedup l).length ≤ 1 ↔ ∀ a, a ∈ l → ∀ b, b ∈ l → a = b := by
  constructor
  · intro h a ha b hb
    have ha' := mem_dedup.2 ha
    have hb' := mem_dedup.2 hb
    generalize dedup l = d at h ha' hb'
    match d, h, ha', hb' with
    | [], _, ha', _ => cases ha'
    | [x], _, ha', hb' =>
      rw [List.mem_singleton.1 ha', List.mem_singleton.1 hb']
    | _ :: _ :: _, h, _, _ =>
      simp only [List.length_cons] at h
      omega
  · intro h
    have hn := nodup_dedup l
    generalize hd : dedup l = d at hn
    match d, hd, hn with
    | [], _, _ => exact Nat.zero_le _
    | [_], _, _ => exact Nat.le_refl _
    | x :: y :: r, hd, hn =>
      have hx : x ∈ l :=
        mem_dedup.1 (by rw [hd]; exact List.mem_cons.2 (Or.inl rfl))
      have hy : y ∈ l :=
        mem_dedup.1 (by
          rw [hd]
          exact List.mem_cons.2 (Or.inr (List.mem_cons.2 (Or.inl rfl))))
      have hxy := h x hx y hy
      subst hxy
      exact absurd (List.mem_cons.2 (Or.inl rfl)) (List.nodup_cons.1 hn).1

theorem map_flatMap_congr {α β γ : Type} {cs : List α} {g h : α → β}
    {k : β → List γ} (hk : ∀ c, c ∈ cs → k (g c) = k (h c)) :
    (cs.map g).flatMap k = (cs.map h).flatMap k := by
  induction cs with
  | nil => rfl
  | cons a cs ih =>
    simp only [List.map_cons, List.flatMap_cons]
    rw [hk a (List.mem_cons.2 (Or.inl rfl)),
      ih (fun c hc => hk c (List.mem_cons.2 (Or.inr hc)))]

/-- An optional part that is present on the right whenever it is on the
left. -/
theorem sub_ite_nil {p q : Bool} {x : List (Op T)} (h : q = true → p = true) :
    Sub (if p then [] else x) (if q then [] else x) := by
  cases p <;> cases q <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact Sub.refl _
  · exact absurd (h rfl) (by decide)
  · exact fun o ho => by cases ho
  · exact Sub.refl _

theorem sub_ite {p q : Bool} {x : List (Op T)} (h : p = true → q = true) :
    Sub (if p then x else []) (if q then x else []) := by
  cases p <;> cases q <;> simp only [Bool.false_eq_true, ↓reduceIte]
  · exact Sub.refl _
  · exact fun o ho => by cases ho
  · exact absurd (h rfl) (by decide)
  · exact Sub.refl _

/-! ### `continues_on` -/

section ContinuesOn

variable (ti : TyInfo T)

theorem nothrowOp_matching {o o' : Op T} (hm : Matching o o') :
    nothrowOp ti o = nothrowOp ti o' := by
  unfold nothrowOp
  rw [hm.cats]

/-- **What `continues_on` does is monotone** in what its child and its
schedule-sender do. -/
theorem contOps_sub {sE s0 cE c0 : List (Op T)} (hs : Sub sE s0)
    (hc : Sub cE c0) : Sub (contOps ti sE cE) (contOps ti s0 c0) := by
  unfold contOps
  refine Sub.append (Sub.append ?_ ?_) ?_
  · intro x hx
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    obtain ⟨o', ho', hm⟩ := hc o ho
    refine ⟨stored o', List.mem_map.2 ⟨o', ho', rfl⟩, ?_⟩
    rw [stored_matching hm]
    exact Matching.refl _
  · apply sub_ite_nil
    intro h
    exact all_of_sub hc
      (fun o o' hm h => (nothrowOp_matching ti hm).trans h) h
  · intro x hx
    rw [List.mem_filter] at hx
    obtain ⟨o', ho', hm⟩ := hs x hx.1
    refine ⟨o', List.mem_filter.2 ⟨ho', ?_⟩, hm⟩
    rw [← hm.tag]
    exact hx.2

variable (fwd : E → E)

/-- The `check-types` of `continues_on`, as drafted. -/
def contCheck (sch c : St E T) (e? : Option E) : Check :=
  (chk (sch.ask (e?.map fwd)) (fun _ => .ok)).and
    (chk (c.ask (e?.map fwd)) (fun ops => .ofBool (ops.all (copyOK ti))))

/-- `continues_on(c, sch)` with the fix: without an environment, the
signatures of the child and of the schedule-sender without one are
transformed. -/
def St.continuesOnFix (sch c : St E T) : St E T :=
  .basicFix (contCheck ti fwd sch c) (contOps ti sch.ndOps c.ndOps)
    (fun e => contOps ti ((sch.wd (fwd e)).getD []) ((c.wd (fwd e)).getD []))

/-- **With the fix, `continues_on` preserves the superset rule.** -/
theorem St.continuesOnFix_sup {sch c : St E T} (hs : sch.Sup) (hc : c.Sup) :
    (St.continuesOnFix ti fwd sch c).Sup := by
  intro ops0 h0 e
  obtain ⟨hck, rfl⟩ := St.basicFix_nd h0
  obtain ⟨hck1, hck2⟩ := Check.and_ok.1 hck
  obtain ⟨so, hso, -⟩ := chk_ok hck1
  obtain ⟨co, hco, hp⟩ := chk_ok hck2
  have hsnd : sch.nd = .sigs so := hso
  have hcnd : c.nd = .sigs co := hco
  obtain ⟨se, hse, hssub⟩ := hs so hsnd (fwd e)
  obtain ⟨ce, hce, hcsub⟩ := hc co hcnd (fwd e)
  have hpe : ce.all (copyOK ti) = true :=
    all_of_sub hcsub (fun o o' hm h => (copyOK_matching ti hm).trans h)
      (Check.ofBool_ok.1 hp)
  have hcke : contCheck ti fwd sch c (some e) = .ok := by
    unfold contCheck
    simp only [Option.map, St.ask, hse, hce, chk, Check.and]
    exact Check.ofBool_ok.2 hpe
  refine ⟨_, St.basicFix_wd hcke, ?_⟩
  simp only [hse, hce, Option.getD, St.ndOps, hsnd, hcnd]
  exact contOps_sub ti hssub hcsub

end ContinuesOn

/-! ### `when_all` -/

section WhenAll

variable [DecidableEq T] (ti : TyInfo T)

omit [DecidableEq T] in
theorem mem_valueOps {ops : List (Op T)} {o : Op T} :
    o ∈ valueOps ops ↔ o ∈ ops ∧ o.tag = .value := by
  unfold valueOps
  rw [List.mem_filter, decide_eq_true_iff]

omit [DecidableEq T] in
theorem valueOps_sub {a b : List (Op T)} (h : Sub a b) {o : Op T}
    (ho : o ∈ valueOps a) : ∃ o', o' ∈ valueOps b ∧ Matching o o' := by
  obtain ⟨hoa, ht⟩ := mem_valueOps.1 ho
  obtain ⟨o', ho', hm⟩ := h o hoa
  exact ⟨o', mem_valueOps.2 ⟨ho', hm.tag ▸ ht⟩, hm⟩

/-- At most one value signature: all value completions match. -/
theorem valueCount_le_one {ops : List (Op T)} :
    valueCount ops ≤ 1 ↔
      ∀ a, a ∈ valueOps ops → ∀ b, b ∈ valueOps ops → a.norm = b.norm := by
  unfold valueCount
  rw [length_dedup_le_one]
  constructor
  · intro h a ha b hb
    exact h _ (List.mem_map.2 ⟨a, ha, rfl⟩) _ (List.mem_map.2 ⟨b, hb, rfl⟩)
  · intro h x hx y hy
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hx
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hy
    exact h a ha b hb

theorem valueCount_le_one_of_sub {a b : List (Op T)} (h : Sub a b)
    (hb : valueCount b ≤ 1) : valueCount a ≤ 1 := by
  rw [valueCount_le_one] at hb ⊢
  intro x hx y hy
  obtain ⟨x', hx', hmx⟩ := valueOps_sub h hx
  obtain ⟨y', hy', hmy⟩ := valueOps_sub h hy
  exact hmx.trans ((hb x' hx' y' hy').trans hmy.symm)

theorem exists_value_of_count {ops : List (Op T)} (h : valueCount ops ≠ 0) :
    ∃ o, o ∈ valueOps ops := by
  unfold valueCount at h
  match hv : valueOps ops with
  | [] =>
    rw [hv] at h
    exact absurd rfl h
  | o :: _ => exact ⟨o, List.mem_cons.2 (Or.inl rfl)⟩

theorem valueCount_ne_zero {ops : List (Op T)} {o : Op T}
    (ho : o ∈ valueOps ops) : valueCount ops ≠ 0 := by
  intro h0
  have hm : o.norm ∈ dedup ((valueOps ops).map Op.norm) :=
    mem_dedup.2 (List.mem_map.2 ⟨o, ho, rfl⟩)
  unfold valueCount at h0
  generalize dedup ((valueOps ops).map Op.norm) = d at hm h0
  match d, hm, h0 with
  | [], hm, _ => cases hm
  | _ :: _, _, h0 => exact Nat.succ_ne_zero _ h0

theorem valueCount_eq_one_of_sub {a b : List (Op T)} (h : Sub a b)
    (hb : valueCount b ≤ 1) (ha : (valueCount a == 1) = true) :
    (valueCount b == 1) = true := by
  have ha1 : valueCount a = 1 := beq_iff_eq.1 ha
  obtain ⟨o, ho⟩ := exists_value_of_count (ops := a) (by omega)
  obtain ⟨o', ho', -⟩ := valueOps_sub h ho
  have := valueCount_ne_zero ho'
  rw [beq_iff_eq]
  omega

omit [DecidableEq T] in
theorem args_moved_of_matching {o o' : Op T} (hm : Matching o o') :
    o.args.map QT.moved = o'.args.map QT.moved := by
  have h := congrArg Op.args (stored_matching hm)
  unfold stored at h
  rw [Op.args_map, Op.args_map] at h
  exact h

/-- The values `when_all` stores for a child are the same with and without
an environment, if the child has a value completion with one. -/
theorem waValues_eq_of_sub {a b : List (Op T)} (h : Sub a b)
    (hb : valueCount b ≤ 1) (ha : valueCount a ≠ 0) :
    waValues a = waValues b := by
  obtain ⟨o, ho⟩ := exists_value_of_count ha
  match hva : valueOps a, hvb : valueOps b with
  | [], _ =>
    rw [hva] at ho
    cases ho
  | oa :: _, [] =>
    have hoa : oa ∈ valueOps a := by
      rw [hva]
      exact List.mem_cons.2 (Or.inl rfl)
    obtain ⟨o', ho', -⟩ := valueOps_sub h hoa
    rw [hvb] at ho'
    cases ho'
  | oa :: _, ob :: _ =>
    have hoa : oa ∈ valueOps a := by
      rw [hva]
      exact List.mem_cons.2 (Or.inl rfl)
    have hob : ob ∈ valueOps b := by
      rw [hvb]
      exact List.mem_cons.2 (Or.inl rfl)
    obtain ⟨o', ho', hm⟩ := valueOps_sub h hoa
    have hm' : Matching oa ob :=
      hm.trans ((valueCount_le_one.1 hb) o' ho' ob hob)
    simp only [waValues, hva, hvb]
    exact args_moved_of_matching hm'

/-- **What `when_all` does is monotone** in what its children do, if no
child has two value signatures. -/
theorem waOps_sub {α : Type} (cs : List α) (g h : α → List (Op T))
    (hsub : ∀ c, c ∈ cs → Sub (g c) (h c))
    (hcnt : ∀ c, c ∈ cs → valueCount (h c) ≤ 1) :
    Sub (waOps ti waValueFix (cs.map g)) (waOps ti waValueFix (cs.map h)) := by
  unfold waOps
  refine Sub.append (Sub.append (Sub.append ?_ ?_) ?_) ?_
  · unfold waValueFix
    by_cases hall : (cs.map g).all (fun ops => valueCount ops == 1) = true
    · have hg : ∀ c, c ∈ cs → (valueCount (g c) == 1) = true := fun c hc =>
        List.all_eq_true.1 hall _ (List.mem_map.2 ⟨c, hc, rfl⟩)
      have hall' : (cs.map h).all (fun ops => valueCount ops == 1) = true := by
        rw [List.all_eq_true]
        intro x hx
        obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
        exact valueCount_eq_one_of_sub (hsub c hc) (hcnt c hc) (hg c hc)
      have heq : (cs.map g).flatMap waValues = (cs.map h).flatMap waValues :=
        map_flatMap_congr (fun c hc =>
          waValues_eq_of_sub (hsub c hc) (hcnt c hc) (by
            have := beq_iff_eq.1 (hg c hc)
            omega))
      simp only [hall, hall', ↓reduceIte, heq]
      exact Sub.refl _
    · simp only [hall]
      exact fun o ho => by cases ho
  · intro x hx
    obtain ⟨ops, hops, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hops
    obtain ⟨o, ho, rfl⟩ := List.mem_map.1 hx
    unfold errorOps at ho
    rw [List.mem_filter] at ho
    obtain ⟨o', ho', hm⟩ := hsub c hc o ho.1
    have ho'e : o' ∈ errorOps (h c) := by
      unfold errorOps
      rw [List.mem_filter]
      refine ⟨ho', ?_⟩
      rw [← hm.tag]
      exact ho.2
    refine ⟨stored o', List.mem_flatMap.2 ⟨h c, List.mem_map.2 ⟨c, hc, rfl⟩,
      List.mem_map.2 ⟨o', ho'e, rfl⟩⟩, ?_⟩
    rw [stored_matching hm]
    exact Matching.refl _
  · apply sub_ite_nil
    intro hh
    rw [List.all_eq_true] at hh ⊢
    intro x hx
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
    exact all_of_sub (hsub c hc)
      (fun o o' hm h => (nothrowOp_matching ti hm).trans h)
      (hh _ (List.mem_map.2 ⟨c, hc, rfl⟩))
  · apply sub_ite
    intro hh
    rw [List.any_eq_true] at hh ⊢
    obtain ⟨x, hx, hany⟩ := hh
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
    rw [List.any_eq_true] at hany
    obtain ⟨o, ho, ht⟩ := hany
    obtain ⟨o', ho', hm⟩ := hsub c hc o ho
    refine ⟨h c, List.mem_map.2 ⟨c, hc, rfl⟩,
      List.any_eq_true.2 ⟨o', ho', ?_⟩⟩
    rw [← hm.tag]
    exact ht

variable (wa : E → E)

/-- The `check-types` of `when_all`, as drafted. -/
def waCheck (cs : List (St E T)) (e? : Option E) : Check :=
  checkAll (cs.map fun c =>
    chk (c.ask (e?.map wa)) (fun ops => .ofBool (waChildOK ti ops)))

/-- `when_all(cs...)` with the fix: without an environment, the children's
signatures without one are combined. The value completion is the one of
#396. -/
def St.whenAllFix (cs : List (St E T)) : St E T :=
  .basicFix (waCheck ti wa cs) (waOps ti waValueFix (cs.map St.ndOps))
    (fun e => waOps ti waValueFix (cs.map fun c => (c.wd (wa e)).getD []))

/-- **With the fix, `when_all` preserves the superset rule.** -/
theorem St.whenAllFix_sup {cs : List (St E T)}
    (hcs : ∀ c, c ∈ cs → c.Sup) : (St.whenAllFix ti wa cs).Sup := by
  intro ops0 h0 e
  obtain ⟨hck, rfl⟩ := St.basicFix_nd h0
  unfold waCheck at hck
  have hall := checkAll_ok.1 hck
  have key : ∀ c, c ∈ cs → ∃ c0 ce, c.nd = .sigs c0 ∧
      c.wd (wa e) = some ce ∧ Sub ce c0 ∧ waChildOK ti c0 = true := by
    intro c hc
    obtain ⟨c0, hc0, hp⟩ := chk_ok (hall _ (List.mem_map.2 ⟨c, hc, rfl⟩))
    have hnd : c.nd = .sigs c0 := hc0
    obtain ⟨ce, hce, hsub⟩ := hcs c hc c0 hnd (wa e)
    exact ⟨c0, ce, hnd, hce, hsub, Check.ofBool_ok.1 hp⟩
  have hcke : waCheck ti wa cs (some e) = .ok := by
    unfold waCheck
    rw [checkAll_ok]
    intro x hx
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
    obtain ⟨c0, ce, -, hce, hsub, hok⟩ := key c hc
    simp only [Option.map, St.ask, hce, chk]
    apply Check.ofBool_ok.2
    unfold waChildOK at hok ⊢
    rw [Bool.and_eq_true] at hok ⊢
    exact ⟨decide_eq_true
        (valueCount_le_one_of_sub hsub (of_decide_eq_true hok.1)),
      all_of_sub hsub (fun o o' hm h => (copyOK_matching ti hm).trans h)
        hok.2⟩
  refine ⟨_, St.basicFix_wd hcke, ?_⟩
  apply waOps_sub ti cs (fun c => (c.wd (wa e)).getD []) St.ndOps
  · intro c hc
    obtain ⟨c0, ce, hnd, hce, hsub, -⟩ := key c hc
    simp only [hce, Option.getD, St.ndOps, hnd]
    exact hsub
  · intro c hc
    obtain ⟨c0, ce, hnd, -, -, hok⟩ := key c hc
    simp only [St.ndOps, hnd]
    unfold waChildOK at hok
    rw [Bool.and_eq_true] at hok
    exact of_decide_eq_true hok.1

end WhenAll

/-! ### `starts_on` -/

section StartsOn

variable (ti : TyInfo T) (env0 : E) (fwd j : E → E)

theorem St.just_sup (ts : List T) : (St.just env0 ts : St E T).Sup := by
  intro ops0 h0 e
  simp only [St.just, St.basic, Ans.sigs.injEq] at h0
  subst h0
  exact ⟨_, rfl, Sub.refl _⟩

/-- `starts_on(sch, c)` with the fix: the lowering does not depend on the
environment, so without one the lowered sender is asked without one, and it
is built from `let_value` and `continues_on` with the fix. -/
def St.startsOnFix (sch c : St E T) (nt : Bool) : St E T :=
  .loweredFix (defaultCheck0 [c])
    (St.letFix ti .value ⟨fun _ => .sender c nt⟩ fwd j
      (St.continuesOnFix ti fwd sch (St.just env0 [])))

/-- **With the fix, `starts_on` preserves the superset rule.** -/
theorem St.startsOnFix_sup {sch c : St E T} {nt : Bool} (hs : sch.Sup)
    (hc : c.Sup) : (St.startsOnFix ti env0 fwd j sch c nt).Sup := by
  apply St.loweredFix_sup
  apply St.letFix_sup
  · exact St.continuesOnFix_sup ti fwd hs (St.just_sup env0 [])
  · intro args s nt' h
    injection h with h1 _
    subst h1
    exact hc

end StartsOn

/-! ### Examples -/

/-- An environment whose stop token can be stopped. -/
def seStop : SE := ⟨true, false⟩

/-- The `run_loop` schedule-sender with the first answer to #405: without an
environment, `set_value_t(), set_stopped_t()`. -/
def exRLFull : St SE Ty2 := St.stoppableFull SE.stop

/-- `continues_on(just(0), sch)` as drafted. -/
def exContDraft : St SE Ty2 :=
  St.continuesOn exTi2 se0 id exRLFull (St.just se0 [.int])

/-- **As drafted, `continues_on` over that sender breaks the superset
rule**: it reports what it does in `env<>`, with no stopped completion. -/
theorem exContDraft_not_sup : ¬exContDraft.Sup := by
  intro h
  obtain ⟨opsE, hw, hs⟩ := h _ rfl seStop
  have hE : opsE = (exContDraft.wd seStop).getD [] := by
    rw [hw]
    rfl
  subst hE
  exact absurd hs (by decide)

/-- `continues_on(just(0), sch)` with the fix. -/
def exContFix : St SE Ty2 :=
  St.continuesOnFix exTi2 id exRLFull (St.just se0 [.int])

theorem exContFix_nd :
    exContFix.nd = .sigs [.value [⟨.int, .rref⟩], .stopped] := rfl

theorem exContFix_sup : exContFix.Sup :=
  St.continuesOnFix_sup exTi2 id (stoppable_full_sup _) (St.just_sup se0 _)

/-- The second answer to #405: the schedule-sender is dependent
(`exRunLoop`). Then so is `continues_on` over it. -/
def exContDep : St SE Ty2 :=
  St.continuesOnFix exTi2 id exRunLoop (St.just se0 [.int])

theorem exContDep_nd : exContDep.nd = .dependent := rfl

theorem exContDep_wd :
    exContDep.wd seStop = some [.value [⟨.int, .rref⟩], .stopped] := rfl

/-- `when_all(schedule(sch))` as drafted, with the value rule of #396. -/
def exWADraft : St SE Ty2 :=
  St.whenAll exTi2 se0 id waValueFix [exRLFull]

/-- **As drafted, `when_all` over that sender breaks the superset rule**
too. -/
theorem exWADraft_not_sup : ¬exWADraft.Sup := by
  intro h
  obtain ⟨opsE, hw, hs⟩ := h _ rfl seStop
  have hE : opsE = (exWADraft.wd seStop).getD [] := by
    rw [hw]
    rfl
  subst hE
  exact absurd hs (by decide)

/-- `when_all(schedule(sch), just(0))` with the fix. -/
def exWAFix : St SE Ty2 :=
  St.whenAllFix exTi2 id [exRLFull, St.just se0 [.int]]

theorem exWAFix_nd :
    exWAFix.nd = .sigs [.value [⟨.int, .rref⟩], .stopped] := rfl

theorem exWAFix_sup : exWAFix.Sup := by
  apply St.whenAllFix_sup
  intro c hc
  rcases List.mem_cons.1 hc with rfl | hc
  · exact stoppable_full_sup _
  · rw [List.mem_singleton.1 hc]
    exact St.just_sup se0 _

/-- With a dependent schedule-sender, `when_all` is dependent. -/
theorem exWADep_nd :
    (St.whenAllFix exTi2 id [exRunLoop, St.just se0 [.int]]).nd =
      .dependent := rfl

/-- `starts_on(sch, just(0))` with the fix. -/
def exStartsOnFix : St SE Ty2 :=
  St.startsOnFix exTi2 se0 id id exRLFull (St.just se0 [.int]) true

theorem exStartsOnFix_nd :
    exStartsOnFix.nd = .sigs [.value [⟨.int, .rref⟩], .stopped] := rfl

theorem exStartsOnFix_sup : exStartsOnFix.Sup :=
  St.startsOnFix_sup exTi2 se0 id id (stoppable_full_sup _)
    (St.just_sup se0 _)

/-- With a dependent schedule-sender, `starts_on` is dependent. -/
theorem exStartsOnDep_nd :
    (St.startsOnFix exTi2 se0 id id exRunLoop (St.just se0 [.int]) true).nd =
      .dependent := rfl

end CS
end StdExec
