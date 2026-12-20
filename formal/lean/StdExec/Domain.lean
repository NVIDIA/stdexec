import StdExec.Signatures

/-!
# Execution domains and `COMMON-DOMAIN`
(models `[exec.domain.indeterminate]` and `COMMON-DOMAIN` of
`[exec.snd.expos]`)

A domain is a tag type. When completions can happen on execution agents of
several domains, the completion domain is `indeterminate_domain<Ds...>`. So a
domain *type* is either a concrete tag or an indeterminate domain over a list
of tags (`Dom`).

Domain tags can have common types of their own, through conversions or a
`common_type` specialization. That is a deliberate part of the design: it lets
a family of related domains resolve to one of them. It is modeled by a
parameter

    ct : D → D → Option D

where `ct a b` is `common_type_t<A, B>` for two concrete tags, if it exists.
Nothing is assumed about `ct` in general; `common_type` is not associative,
for one.

What a common type is *for* is sound dispatch: a tag that converts to another
can be dispatched as that other one. The draft does not say so
(cplusplus/sender-receiver#368). `SoundCt`, at
the end of this file, states it as a requirement on `ct`, and the results that
need it take it as a hypothesis.

`common_type` on domain types then follows `ct` for two tags, and the remarks
of `[exec.domain.indeterminate]` otherwise:

* two indeterminate domains: an indeterminate domain over both lists, without
  duplicates;
* an indeterminate domain and a tag `D`: `D` if the list is empty, otherwise
  as if `D` were `indeterminate_domain<D>`.

`common_type_t<Ts...>` of a pack folds from the left and has no result if any
step has none. `COMMON-DOMAIN(ds...)` is that common type if it exists, and
otherwise `indeterminate_domain` over the argument *types* with duplicates
removed. Those arguments can themselves be indeterminate domains, so the
fallback can be nested; `CommonDomain` records which case arose.

Results, for any `ct`:

* `gen_commonDomain` (nothing appears from nowhere): every tag the result
  stands for is an argument tag, or is built from argument tags by `ct`.
* `absorbs_commonDomain` (nothing is lost): every argument tag is in the
  result, or was folded by `ct`, perhaps in several steps, into a tag that is.

When distinct tags have no common type (`Discrete`), these say that the result
stands for exactly the union of the argument tags (`mem_tags_commonDomain`).

And: the *type* that `COMMON-DOMAIN` produces depends on argument order, and
can be a nested indeterminate domain (`commonDomain_order_flat`,
`commonDomain_order_nested`).

Making the type canonical would need a compile-time sort of the pack, so the
model instead says when two domain types are *interchangeable* (`Dom.Equiv`):
the same tag, or indeterminate domains over the same set of tags.
`commonDomainFlat` is `COMMON-DOMAIN` with a fallback that flattens; it is
never nested, stands for the same tags, and gives interchangeable types for
the two orders above (`commonDomainFlat_order_equiv`).
-/

namespace StdExec

/-- A domain type: a concrete tag, or `indeterminate_domain<ds...>`. -/
inductive Dom (D : Type) where
  | tag (d : D)
  | indet (ds : List D)
  deriving DecidableEq

/-- `x` is one of the tags `S`, or is built from them by taking common
types. -/
inductive Gen {D : Type} (ct : D → D → Option D) (S : D → Prop) : D → Prop where
  | base {x : D} (h : S x) : Gen ct S x
  | common {x y z : D} (hx : Gen ct S x) (hy : Gen ct S y)
      (h : ct x y = some z) : Gen ct S z

/-- `x` is `w`, or was folded into `w` by taking common types, perhaps in
several steps. -/
inductive Absorbs {D : Type} (ct : D → D → Option D) : D → D → Prop where
  | refl (x : D) : Absorbs ct x x
  | left {x y z w : D} (h : ct x y = some z) (hw : Absorbs ct z w) :
      Absorbs ct x w
  | right {x y z w : D} (h : ct y x = some z) (hw : Absorbs ct z w) :
      Absorbs ct x w

/-- Distinct tags have no common type, and a tag is its own common type with
itself or has none. -/
def Discrete {D : Type} (ct : D → D → Option D) : Prop :=
  ∀ a b c, ct a b = some c → a = b ∧ c = a

/-- The `common_type` under which tags are unrelated: a tag with itself. -/
def discreteCt {D : Type} [DecidableEq D] (a b : D) : Option D :=
  if a = b then some a else none

theorem discrete_discreteCt {D : Type} [DecidableEq D] :
    Discrete (discreteCt (D := D)) := by
  intro a b c h
  unfold discreteCt at h
  split at h
  · rename_i hab
    cases h
    exact ⟨hab, rfl⟩
  · cases h

section GenAbsorbs

variable {D : Type} {ct : D → D → Option D}

theorem Gen.bind {S S' : D → Prop} (h : ∀ t, S t → Gen ct S' t) {x : D}
    (hx : Gen ct S x) : Gen ct S' x := by
  induction hx with
  | base hs => exact h _ hs
  | common _ _ hc ihx ihy => exact Gen.common ihx ihy hc

theorem Gen.mono {S S' : D → Prop} (h : ∀ t, S t → S' t) {x : D}
    (hx : Gen ct S x) : Gen ct S' x :=
  hx.bind fun t ht => Gen.base (h t ht)

theorem Absorbs.trans {x y z : D} (h₁ : Absorbs ct x y)
    (h₂ : Absorbs ct y z) : Absorbs ct x z := by
  induction h₁ with
  | refl _ => exact h₂
  | left h _ ih => exact Absorbs.left h (ih h₂)
  | right h _ ih => exact Absorbs.right h (ih h₂)

/-- With unrelated tags, nothing new can be built. -/
theorem Gen.of_discrete (hd : Discrete ct) {S : D → Prop} {x : D}
    (hx : Gen ct S x) : S x := by
  induction hx with
  | base hs => exact hs
  | common _ _ hc ihx _ =>
    obtain ⟨_, hz⟩ := hd _ _ _ hc
    rw [hz]
    exact ihx

/-- With unrelated tags, nothing is folded into anything else. -/
theorem Absorbs.of_discrete (hd : Discrete ct) {x w : D}
    (h : Absorbs ct x w) : x = w := by
  induction h with
  | refl _ => rfl
  | left hc _ ih =>
    obtain ⟨_, hz⟩ := hd _ _ _ hc
    rw [hz] at ih
    exact ih
  | right hc _ ih =>
    obtain ⟨hyx, hz⟩ := hd _ _ _ hc
    rw [hz, hyx] at ih
    exact ih

end GenAbsorbs

namespace Dom

variable {D : Type}

/-- The concrete tags a domain type stands for. -/
def tags : Dom D → List D
  | tag d => [d]
  | indet ds => ds

/-- Two domain types are interchangeable: the same tag, or indeterminate
domains over the same set of tags. The order of an indeterminate domain's pack
is not canonical, and it does not affect behavior, since
`indeterminate_domain::transform_sender` always defers to `default_domain`. A
tag and an indeterminate domain are never interchangeable, even
`D` and `indeterminate_domain<D>`: they dispatch differently. -/
def Equiv : Dom D → Dom D → Prop
  | tag a, tag b => a = b
  | indet ds, indet es => ∀ x, x ∈ ds ↔ x ∈ es
  | _, _ => False

theorem Equiv.refl (a : Dom D) : a.Equiv a := by
  cases a with
  | tag a => exact Eq.refl a
  | indet ds => exact fun _ => Iff.rfl

theorem Equiv.symm {a b : Dom D} (h : a.Equiv b) : b.Equiv a := by
  cases a <;> cases b <;> simp only [Equiv] at h ⊢
  · exact h.symm
  · exact fun x => (h x).symm

theorem Equiv.trans {a b c : Dom D} (h₁ : a.Equiv b) (h₂ : b.Equiv c) :
    a.Equiv c := by
  cases a <;> cases b <;> cases c <;> simp only [Equiv] at h₁ h₂ ⊢
  · exact h₁.trans h₂
  · exact fun x => (h₁ x).trans (h₂ x)

/-- Interchangeable domain types stand for the same tags. -/
theorem Equiv.mem_tags {a b : Dom D} (h : a.Equiv b) (x : D) :
    x ∈ a.tags ↔ x ∈ b.tags := by
  cases a <;> cases b <;> simp only [Equiv] at h
  · subst h
    exact Iff.rfl
  · exact h x

/-- Two possibly ill-formed domain queries agree up to interchangeability:
both ill-formed, or both well-formed with interchangeable types. -/
def OptEquiv : Option (Dom D) → Option (Dom D) → Prop
  | some a, some b => a.Equiv b
  | none, none => True
  | _, _ => False

theorem OptEquiv.refl (a : Option (Dom D)) : OptEquiv a a := by
  cases a with
  | none => exact True.intro
  | some a => exact Equiv.refl a

variable [DecidableEq D] (ct : D → D → Option D)

/-- `common_type_t<A, B>` for two domain types, if it exists. -/
def common2 : Dom D → Dom D → Option (Dom D)
  | tag a, tag b => (ct a b).map tag
  | indet ds, indet es => some (indet (dedup (ds ++ es)))
  | indet [], tag d => some (tag d)
  | indet (e :: es), tag d => some (indet (dedup (e :: es ++ [d])))
  | tag d, indet [] => some (tag d)
  | tag d, indet (e :: es) => some (indet (dedup (d :: e :: es)))

/-- `common_type_t<Ts...>` for a pack of domain types, if it exists. -/
def commonType : List (Dom D) → Option (Dom D)
  | [] => none
  | d :: rest => rest.foldlM (common2 ct) d

variable {ct}

/-- The common type of two domain types is either the tags' own common type,
or stands for the tags of both. -/
theorem common2_cases {a b c : Dom D} (h : common2 ct a b = some c) :
    (∃ a' b' z, a = tag a' ∧ b = tag b' ∧ ct a' b' = some z ∧ c = tag z) ∨
      ∀ x, x ∈ c.tags ↔ x ∈ a.tags ∨ x ∈ b.tags := by
  cases a with
  | tag a =>
    cases b with
    | tag b =>
      cases hz : ct a b with
      | none => simp [common2, hz] at h
      | some z =>
        simp [common2, hz] at h
        exact Or.inl ⟨a, b, z, rfl, rfl, hz, h.symm⟩
    | indet ds =>
      right
      intro x
      cases ds with
      | nil =>
        simp only [common2] at h
        cases h
        simp [tags]
      | cons e es =>
        simp only [common2] at h
        cases h
        simp [tags, mem_dedup]
  | indet ds =>
    right
    intro x
    cases b with
    | tag d =>
      cases ds with
      | nil =>
        simp only [common2] at h
        cases h
        simp [tags]
      | cons e es =>
        simp only [common2] at h
        cases h
        simp [tags, mem_dedup, or_assoc]
    | indet es =>
      simp only [common2] at h
      cases h
      simp [tags, mem_dedup]

theorem gen_common2 {a b c : Dom D} (h : common2 ct a b = some c) {x : D}
    (hx : x ∈ c.tags) : Gen ct (fun t => t ∈ a.tags ∨ t ∈ b.tags) x := by
  rcases common2_cases h with ⟨a', b', z, rfl, rfl, hz, rfl⟩ | hiff
  · have hxz : x = z := by simpa [tags] using hx
    subst hxz
    exact Gen.common (Gen.base (Or.inl (by simp [tags])))
      (Gen.base (Or.inr (by simp [tags]))) hz
  · exact Gen.base ((hiff x).1 hx)

theorem absorbs_common2 {a b c : Dom D} (h : common2 ct a b = some c) {t : D}
    (ht : t ∈ a.tags ∨ t ∈ b.tags) : ∃ x, x ∈ c.tags ∧ Absorbs ct t x := by
  rcases common2_cases h with ⟨a', b', z, rfl, rfl, hz, rfl⟩ | hiff
  · refine ⟨z, by simp [tags], ?_⟩
    rcases ht with ht | ht
    · have : t = a' := by simpa [tags] using ht
      subst this
      exact Absorbs.left hz (Absorbs.refl _)
    · have : t = b' := by simpa [tags] using ht
      subst this
      exact Absorbs.right hz (Absorbs.refl _)
  · exact ⟨t, (hiff t).2 ht, Absorbs.refl _⟩

theorem gen_foldlM :
    ∀ (rest : List (Dom D)) (d c : Dom D),
      rest.foldlM (common2 ct) d = some c → ∀ x, x ∈ c.tags →
        Gen ct (fun t => t ∈ d.tags ∨ ∃ e, e ∈ rest ∧ t ∈ e.tags) x
  | [], d, c, h, x, hx => by
    simp only [List.foldlM_nil] at h
    cases h
    exact Gen.base (Or.inl hx)
  | e :: rest, d, c, h, x, hx => by
    simp only [List.foldlM_cons] at h
    cases hm : common2 ct d e with
    | none => rw [hm] at h; cases h
    | some m =>
      rw [hm] at h
      refine (gen_foldlM rest m c h x hx).bind ?_
      rintro t (ht | ⟨e', he', ht⟩)
      · refine (gen_common2 hm ht).mono ?_
        rintro u (hu | hu)
        · exact Or.inl hu
        · exact Or.inr ⟨e, List.mem_cons_self, hu⟩
      · exact Gen.base (Or.inr ⟨e', List.mem_cons_of_mem _ he', ht⟩)

theorem absorbs_foldlM :
    ∀ (rest : List (Dom D)) (d c : Dom D),
      rest.foldlM (common2 ct) d = some c → ∀ t,
        (t ∈ d.tags ∨ ∃ e, e ∈ rest ∧ t ∈ e.tags) →
        ∃ x, x ∈ c.tags ∧ Absorbs ct t x
  | [], d, c, h, t, ht => by
    simp only [List.foldlM_nil] at h
    cases h
    rcases ht with ht | ⟨e, he, _⟩
    · exact ⟨t, ht, Absorbs.refl _⟩
    · cases he
  | e :: rest, d, c, h, t, ht => by
    simp only [List.foldlM_cons] at h
    cases hm : common2 ct d e with
    | none => rw [hm] at h; cases h
    | some m =>
      rw [hm] at h
      have step : ∀ u, (u ∈ d.tags ∨ u ∈ e.tags) →
          ∃ x, x ∈ c.tags ∧ Absorbs ct u x := by
        intro u hu
        obtain ⟨y, hy, hay⟩ := absorbs_common2 hm hu
        obtain ⟨x, hx, hax⟩ := absorbs_foldlM rest m c h y (Or.inl hy)
        exact ⟨x, hx, hay.trans hax⟩
      rcases ht with ht | ⟨e', he', ht⟩
      · exact step t (Or.inl ht)
      · rcases List.mem_cons.1 he' with rfl | he'
        · exact step t (Or.inr ht)
        · exact absorbs_foldlM rest m c h t (Or.inr ⟨e', he', ht⟩)

end Dom

/-- The result of `COMMON-DOMAIN`. -/
inductive CommonDomain (D : Type) where
  /-- The arguments have a common type. -/
  | type (d : Dom D)
  /-- They do not: `indeterminate_domain` over the argument types, which can
  themselves be indeterminate domains. -/
  | indeterminate (ds : List (Dom D))
  deriving DecidableEq

namespace CommonDomain

variable {D : Type}

/-- The concrete tags the result stands for. -/
def tags : CommonDomain D → List D
  | type d => d.tags
  | indeterminate ds => ds.flatMap Dom.tags

/-- The result is an indeterminate domain with an indeterminate domain among
its arguments. -/
def isNested : CommonDomain D → Bool
  | type _ => false
  | indeterminate ds =>
    ds.any fun d =>
      match d with
      | .indet _ => true
      | .tag _ => false

end CommonDomain

section

variable {D : Type} [DecidableEq D] (ct : D → D → Option D)

/-- `COMMON-DOMAIN(ds...)`. -/
def commonDomain (ds : List (Dom D)) : CommonDomain D :=
  match Dom.commonType ct ds with
  | some d => .type d
  | none => .indeterminate (dedup ds)

variable {ct}

/-- **Nothing appears from nowhere.** Every tag `COMMON-DOMAIN` stands for is
an argument tag or is built from argument tags by taking common types. -/
theorem gen_commonDomain (ds : List (Dom D)) {x : D}
    (hx : x ∈ (commonDomain ct ds).tags) :
    Gen ct (fun t => ∃ d, d ∈ ds ∧ t ∈ d.tags) x := by
  unfold commonDomain at hx
  cases h : Dom.commonType ct ds with
  | none =>
    rw [h] at hx
    simp only [CommonDomain.tags, List.mem_flatMap, mem_dedup] at hx
    exact Gen.base hx
  | some c =>
    rw [h] at hx
    cases ds with
    | nil => simp [Dom.commonType] at h
    | cons d rest =>
      refine (Dom.gen_foldlM rest d c h x hx).mono ?_
      rintro t (ht | ⟨e, he, ht⟩)
      · exact ⟨d, List.mem_cons_self, ht⟩
      · exact ⟨e, List.mem_cons_of_mem _ he, ht⟩

/-- **Nothing is lost.** Every argument tag is among the tags `COMMON-DOMAIN`
stands for, or was folded into one of them by taking common types. -/
theorem absorbs_commonDomain (ds : List (Dom D)) {d : Dom D} {t : D}
    (hd : d ∈ ds) (ht : t ∈ d.tags) :
    ∃ x, x ∈ (commonDomain ct ds).tags ∧ Absorbs ct t x := by
  unfold commonDomain
  cases h : Dom.commonType ct ds with
  | none =>
    refine ⟨t, ?_, Absorbs.refl _⟩
    simp only [CommonDomain.tags, List.mem_flatMap, mem_dedup]
    exact ⟨d, hd, ht⟩
  | some c =>
    cases ds with
    | nil => cases hd
    | cons d₀ rest =>
      rcases List.mem_cons.1 hd with rfl | hd
      · exact Dom.absorbs_foldlM rest d c h t (Or.inl ht)
      · exact Dom.absorbs_foldlM rest d₀ c h t (Or.inr ⟨d, hd, ht⟩)

/-- **With unrelated tags, `COMMON-DOMAIN` stands for the union of its
arguments' tags.** -/
theorem mem_tags_commonDomain (hd : Discrete ct) (ds : List (Dom D)) (x : D) :
    x ∈ (commonDomain ct ds).tags ↔ ∃ d, d ∈ ds ∧ x ∈ d.tags := by
  constructor
  · intro hx
    exact (gen_commonDomain ds hx).of_discrete hd
  · rintro ⟨d, hdm, hx⟩
    obtain ⟨y, hy, hay⟩ := absorbs_commonDomain (ct := ct) ds hdm hx
    rw [hay.of_discrete hd]
    exact hy

/-- So, with unrelated tags, what it stands for does not depend on the order
of the arguments, or on repetition among them. -/
theorem commonDomain_tags_congr (hd : Discrete ct) {as bs : List (Dom D)}
    (h : ∀ d, d ∈ as ↔ d ∈ bs) (x : D) :
    x ∈ (commonDomain ct as).tags ↔ x ∈ (commonDomain ct bs).tags := by
  rw [mem_tags_commonDomain hd, mem_tags_commonDomain hd]
  constructor
  · rintro ⟨d, hd, hx⟩
    exact ⟨d, (h d).1 hd, hx⟩
  · rintro ⟨d, hd, hx⟩
    exact ⟨d, (h d).2 hd, hx⟩

/-- Two tags with a common type: the result is that type. -/
theorem commonDomain_pair {a b c : D} (h : ct a b = some c) :
    commonDomain ct [Dom.tag a, Dom.tag b] = .type (Dom.tag c) := by
  simp [commonDomain, Dom.commonType, Dom.common2, h]

/-- Two different tags with no common type: the result is the indeterminate
domain over the two. -/
theorem commonDomain_pair_none {a b : D} (h : ct a b = none) (hne : a ≠ b) :
    commonDomain ct [Dom.tag a, Dom.tag b] =
      .indeterminate [Dom.tag a, Dom.tag b] := by
  simp [commonDomain, Dom.commonType, Dom.common2, h, dedup, hne]

end

/-! ### A flattening fallback

A possible repair: when there is no common type, form the indeterminate domain
over the arguments' *tags*, so that an argument `indeterminate_domain<Es...>`
contributes `Es...`. The result is then always a `Dom`: never nested. It
stands for the same tags as `COMMON-DOMAIN` does. -/

section

variable {D : Type} [DecidableEq D] (ct : D → D → Option D)

/-- `COMMON-DOMAIN` with a fallback that flattens. -/
def commonDomainFlat (ds : List (Dom D)) : Dom D :=
  match Dom.commonType ct ds with
  | some d => d
  | none => .indet (dedup (ds.flatMap Dom.tags))

variable {ct}

/-- Flattening does not change what the result stands for. -/
theorem mem_tags_commonDomainFlat (ds : List (Dom D)) (x : D) :
    x ∈ (commonDomainFlat ct ds).tags ↔ x ∈ (commonDomain ct ds).tags := by
  unfold commonDomainFlat commonDomain
  cases Dom.commonType ct ds with
  | none => simp [Dom.tags, CommonDomain.tags, mem_dedup, List.mem_flatMap]
  | some c => exact Iff.rfl

end

/-! ### The type depends on the order of the arguments

Take three unrelated tags `0`, `1`, `2`, and the arguments `0`, `1` and
`indeterminate_domain<2>`.

With the indeterminate domain in the middle, each step of the left fold has a
common type, and the result is the flat `indeterminate_domain<0, 2, 1>`.

With it last, the first step is the common type of the two unrelated tags
`0` and `1`, which does not exist. So the whole common type does not exist,
and the fallback is `indeterminate_domain` over the three argument types:
`indeterminate_domain<0, 1, indeterminate_domain<2>>`, a nested one. -/

theorem commonDomain_order_flat :
    commonDomain discreteCt [Dom.tag 0, .indet [2], .tag 1] =
      .type (.indet [0, 2, 1]) := by
  decide

theorem commonDomain_order_nested :
    commonDomain discreteCt [Dom.tag 0, .tag 1, .indet [2]] =
      .indeterminate [.tag 0, .tag 1, .indet [2]] := by
  decide

/-- With the flattening fallback, the two orders give interchangeable
types. -/
theorem commonDomainFlat_order_equiv :
    (commonDomainFlat discreteCt [Dom.tag 0, .indet [2], .tag 1]).Equiv
      (commonDomainFlat discreteCt [Dom.tag 0, .tag 1, .indet [2]]) := by
  have h₁ : commonDomainFlat discreteCt [Dom.tag 0, .indet [2], .tag 1] =
      .indet [0, 2, 1] := by decide
  have h₂ : commonDomainFlat discreteCt [Dom.tag 0, .tag 1, .indet [2]] =
      .indet [0, 1, 2] := by decide
  rw [h₁, h₂]
  intro x
  constructor <;> rintro h <;> simp at h ⊢ <;> omega

theorem commonDomain_nested :
    (commonDomain discreteCt [Dom.tag 0, .tag 1, .indet [2]]).isNested =
      true := by
  decide

/-! ### What a common type means: sound dispatch

A conversion between domain tags says that one domain *is a* special case of
another. If the domain of one GPU model converts to a general GPU domain, then
work in the model's domain can soundly be dispatched as general GPU work. The
dispatch may pick a less specialized implementation, but not a wrong one.

`le x y` reads: dispatching on `y` is sound for work in `x`. A `common_type`
respects that order when the common type of two tags is sound for both
(`SoundCt`). Then:

* dispatching on `COMMON-DOMAIN` is sound for each of its arguments
  (`commonDomain_sound`);
* a domain type *covers* a tag (`Dom.Covers`) only if the tag can soundly be
  dispatched as one of the tags the type stands for (`Dom.Covers.sound`).
  Covering is what an advertised completion domain owes the domain a
  completion actually happens in. -/

/-- `ct` respects the dispatch order `le`: `le` is reflexive and transitive,
and a common type is sound for both of the tags it is the common type of. -/
structure SoundCt {D : Type} (le : D → D → Prop) (ct : D → D → Option D) :
    Prop where
  refl : ∀ x, le x x
  trans : ∀ {x y z}, le x y → le y z → le x z
  left : ∀ {x y z}, ct x y = some z → le x z
  right : ∀ {x y z}, ct x y = some z → le y z

/-- A tag can soundly be dispatched as any tag it was folded into. -/
theorem Absorbs.le {D : Type} {le : D → D → Prop} {ct : D → D → Option D}
    (h : SoundCt le ct) {x w : D} (ha : Absorbs ct x w) : le x w := by
  induction ha with
  | refl _ => exact h.refl _
  | left hc _ ih => exact h.trans (h.left hc) ih
  | right hc _ ih => exact h.trans (h.right hc) ih

/-- **Dispatching on `COMMON-DOMAIN` is sound for every argument.** Each
argument tag can soundly be dispatched as one of the tags the result stands
for. -/
theorem commonDomain_sound {D : Type} [DecidableEq D] {le : D → D → Prop}
    {ct : D → D → Option D} (h : SoundCt le ct) (ds : List (Dom D))
    {d : Dom D} {t : D} (hd : d ∈ ds) (ht : t ∈ d.tags) :
    ∃ x, x ∈ (commonDomain ct ds).tags ∧ le t x := by
  obtain ⟨x, hx, ha⟩ := absorbs_commonDomain (ct := ct) ds hd ht
  exact ⟨x, hx, ha.le h⟩

/-- A domain type *covers* a tag: the tag is one of the tags the type stands
for, or was folded into one of them by taking common types. This is what a
`COMMON-DOMAIN` does to each of its arguments (`absorbs_commonDomain`). -/
def Dom.Covers {D : Type} (ct : D → D → Option D) (d : Dom D) (x : D) : Prop :=
  ∃ y, y ∈ d.tags ∧ Absorbs ct x y

/-- A tag covers itself. -/
theorem Dom.Covers.tag_self {D : Type} (ct : D → D → Option D) (x : D) :
    Dom.Covers ct (.tag x) x :=
  ⟨x, by simp [Dom.tags], Absorbs.refl x⟩

/-- An indeterminate domain covers each of its tags. -/
theorem Dom.Covers.of_mem {D : Type} (ct : D → D → Option D) {ds : List D}
    {x : D} (h : x ∈ ds) : Dom.Covers ct (.indet ds) x :=
  ⟨x, h, Absorbs.refl x⟩

/-- When tags are unrelated, covering is membership. -/
theorem Dom.Covers.mem_of_discrete {D : Type} {ct : D → D → Option D}
    (hd : Discrete ct) {d : Dom D} {x : D} (h : Dom.Covers ct d x) :
    x ∈ d.tags := by
  obtain ⟨y, hy, ha⟩ := h
  rw [ha.of_discrete hd]
  exact hy

/-- **A covered tag can soundly be dispatched as one of the tags the type
stands for.** -/
theorem Dom.Covers.sound {D : Type} {le : D → D → Prop}
    {ct : D → D → Option D} (h : SoundCt le ct) {d : Dom D} {x : D}
    (hc : Dom.Covers ct d x) : ∃ y, y ∈ d.tags ∧ le x y := by
  obtain ⟨y, hy, ha⟩ := hc
  exact ⟨y, hy, ha.le h⟩

/-! ### Example: a GPU domain and a domain for one GPU model

Three tags: a CPU domain, a general GPU domain, and the domain of one GPU
model (`model`). The model's domain converts to the GPU domain, so their
common type is the GPU domain. Neither is related to the CPU domain. -/

inductive GpuDom where
  | cpu
  | gpu
  | model
  deriving DecidableEq

/-- The common types: the model's domain and the GPU domain have the GPU
domain; otherwise only a tag with itself. -/
def gpuCt : GpuDom → GpuDom → Option GpuDom
  | .model, .gpu => some .gpu
  | .gpu, .model => some .gpu
  | a, b => if a = b then some a else none

/-- The dispatch order: every domain as itself, and the model's as GPU. -/
def gpuLe (x y : GpuDom) : Prop :=
  x = y ∨ (x = .model ∧ y = .gpu)

theorem soundCt_gpu : SoundCt gpuLe gpuCt where
  refl := fun _ => Or.inl rfl
  trans := by
    intro x y z h₁ h₂
    cases x <;> cases y <;> cases z <;> simp_all [gpuLe]
  left := by
    intro x y z h
    cases x <;> cases y <;> cases z <;> simp_all [gpuCt, gpuLe]
  right := by
    intro x y z h
    cases x <;> cases y <;> cases z <;> simp_all [gpuCt, gpuLe]

/-- Work in the model's domain together with general GPU work is GPU work. -/
theorem commonDomain_model_gpu :
    commonDomain gpuCt [Dom.tag .model, .tag .gpu] = .type (.tag .gpu) := by
  decide

/-- Work in the model's domain together with CPU work has no common domain:
the result is the indeterminate domain over both. -/
theorem commonDomain_model_cpu :
    commonDomain gpuCt [Dom.tag .model, .tag .cpu] =
      .indeterminate [.tag .model, .tag .cpu] := by
  decide

/-- A sender that completes in the model's domain may advertise the GPU
domain... -/
theorem covers_gpu_model : Dom.Covers gpuCt (.tag .gpu) .model :=
  ⟨.gpu, by simp [Dom.tags], Absorbs.left (y := .gpu) rfl (Absorbs.refl _)⟩

/-- ...and may advertise `indeterminate_domain<GPU, CPU>`, which does not
list the model's domain... -/
theorem covers_indet_model : Dom.Covers gpuCt (.indet [.gpu, .cpu]) .model :=
  ⟨.gpu, by simp [Dom.tags], Absorbs.left (y := .gpu) rfl (Absorbs.refl _)⟩

/-- ...but a sender that completes in the general GPU domain may not
advertise the model's domain. -/
theorem not_covers_model_gpu : ¬ Dom.Covers gpuCt (.tag .model) .gpu := by
  intro h
  obtain ⟨y, hy, hle⟩ := h.sound soundCt_gpu
  simp [Dom.tags] at hy
  subst hy
  simp [gpuLe] at hle

end StdExec
