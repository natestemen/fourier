import Fourier.OpenOrbit

/-!
# Counting the old-column assignment orbit

The subgroup of compatible old relabelings is a product of symmetric
groups with the actual unmatched column lengths. Its action on a signed
assignment cancels the relative parity exactly. The whole orbit sum can
therefore be evaluated at a single mask, times a product of factorials.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Young.Cut.Panel Young.SignedInduction Edge Strip
variable {m k n q i j r : ℕ} {g : Geometry}

namespace OldNames
variable (S : Series (m+k) q) (start : S.cut 0 = m)

theorem injective : Function.Injective (S.colors start).relabel := by
  intro p t h
  funext i
  apply Equiv.ext
  intro j
  apply ((S.colors start).band i).inj
  rw [← Colors.on_band,← Colors.on_band,h]

theorem stable (p : (S.colors start).Names) :
    Stable S.cut q ((S.colors start).relabel p) := by
  let c := S.colors start
  have fixed (a : Fin (m+k)) (ha : a.val < S.cut 0) : c.relabel p a = a :=
    c.fixed p ⟨a.val,ha.trans_eq start⟩
  refine ⟨fixed,?_⟩
  intro t ht a
  by_cases lo : a.val < S.cut 0
  · rw [fixed a lo]
  obtain ⟨i,j,rfl⟩ := S.locate a (le_of_not_gt lo)
  change (c.relabel p ((c.band i).slot j)).val < S.cut t ↔ _
  rw [Colors.on_band]
  change ((S.interval i).slot (p i j)).val < S.cut t ↔ _
  have l := S.bounds i j
  have h := S.bounds i (p i j)
  rcases le_or_gt t i.val with ti|it
  · have := S.mono ti i.isLt.le
    omega
  · have := S.mono (show i.val+1 ≤ t from it) ht
    omega

include start in
theorem complete {p : GroupN (m+k)} (hp : Stable S.cut q p) :
    ∃ v : (S.colors start).Names, (S.colors start).relabel v = p := by
  let c := S.colors start
  have sub (i : Fin q) (j : Fin (c.length i)) :
      ∃ k, (c.band i).slot k = p ((c.band i).slot j) := by
    let a := (S.interval i).slot j
    have e := hp.cut i.val i.isLt.le a
    exact S.contains i _ (not_lt.mp (fun h => (S.bounds i j).1.not_gt (e.mp h)))
      ((hp.cut (i.val+1) i.isLt a).mpr (S.bounds i j).2)
  let f := fun i j => (sub i j).choose
  have inj (i : Fin q) : Function.Injective (f i) := by
    intro a b e
    exact (c.band i).inj (p.injective ((sub i a).choose_spec.symm.trans
      ((congrArg (c.band i).slot e).trans (sub i b).choose_spec)))
  let v : c.Names := fun i => Equiv.ofBijective (f i) (Finite.injective_iff_bijective.mp (inj i))
  have fixed : Young.Cut.Tail m k p := fun i => hp.fixed _ (i.isLt.trans_eq start.symm)
  exact ⟨v,(c.uniquely fixed (fun i j => (sub i j).choose_spec.symm)).symm⟩

theorem number : Fintype.card (S.colors start).Names =
    ∏ i : Fin q, (S.amount i.val).factorial := by
  refine Eq.trans (Fintype.card_pi (α := fun i : Fin q => GroupN (S.amount i.val))) ?_
  simp [GroupN,Fintype.card_perm]

end OldNames

namespace Inbound

variable (s : g.Opposite r q) (x : g.OpenInput r q)

/-- Series of the old columns, in the endpoint rank used by Relative. -/
def runs : Series ((chain x 0).card + left x 0) q where
  g := g.byColumn
  D := chain x
  valid := fun _ h => valid x h
  finish := (congrArg YoungDiagram.card (final x)).trans (length x (Nat.zero_le q))

def colors := (runs x).colors (n := (chain x 0).card) (k := left x 0) rfl

theorem names_fixed (p : (colors x).Names) :
    Stable (fun i => (chain x i).card) q ((colors x).relabel p) := OldNames.stable (runs x) rfl p


private theorem stable_shift {m n : ℕ} (e : m = n) {J : ℕ → ℕ} {p : GroupN m}
    (hp : Stable J q p) : Stable J q (Stream.recast e p) := by subst n;exact hp

variable {u : Packet g.left g.right (chain x 0) (g.rest q 0)} {b c : g.Pending q 0}

theorem relative_stable (dense : u.Dense) (hb : u.assign b ≠ 0) (hc : (data s x).assign c ≠ 0)
    {p : Packet.RelativePerm (chain x 0) g.right}
    (rel : Packet.Relative (chain x 0) g.right b c p) :
    Stable (runs x).cut q p := by
  constructor
  · intro i hi
    exact rel.1 ⟨i.val,hi⟩
  · intro i hi a
    have lo : g.left.card ≤ g.rank i := g.rank_mono (Nat.zero_le _)
    have up : g.rank i ≤ g.left.card + g.rest q 0 :=
      (g.rank_mono hi).trans_eq (g.rank_rest (Nat.zero_le q))
    have h := rel.cuts hb hc dense lo up
      ((mono x hi le_rfl).trans_eq (congrArg YoungDiagram.card (final x))) (threshold s x hi)
      a.val (a.isLt.trans_eq (data s x).size.symm)
    rw [image_at] at h
    exact h

variable (d : Orientation)

theorem phase_count (dense : u.Dense) (hb : u.assign b ≠ 0) (hc : (data s x).assign c ≠ 0) :
    Packet.phaseAt (chain x 0) g.right d b c =
      ∑ τ : (colors x).Names, if wire b = image ((colors x).relabel τ) ∘ wire c
        then (d.character ((colors x).relabel τ) : ℂ) else 0 := by
  unfold Packet.phaseAt
  split
  · rename_i h
    have rel := h.choose_spec
    obtain ⟨τ,he⟩ := OldNames.complete (runs x) rfl (relative_stable s x dense hb hc rel)
    change (colors x).relabel τ = h.choose at he
    erw [Fintype.sum_eq_single τ]
    · rw [he]
      exact (if_pos rel.2).symm
    · intro σ ne
      refine if_neg fun eq => ne ?_
      have step : Packet.Relative (chain x 0) g.right b c ((colors x).relabel σ) :=
        ⟨(colors x).fixed _,eq⟩
      exact OldNames.injective (runs x) rfl ((step.unique rel).trans he.symm)
  · rename_i no
    exact (Finset.sum_eq_zero fun τ _ =>
      if_neg fun h => no ⟨(colors x).relabel τ,(colors x).fixed τ,h⟩).symm

private theorem char_cast (e : m = n) (p : GroupN m) :
    d.character (Stream.recast e p) = d.character p := by subst n;rfl

private theorem char_sq {m : ℕ} (p : GroupN m) :
    (d.character p : ℂ) * (d.character p : ℂ) = 1 := by
  have e : d.character p = d.character p⁻¹ := by cases d <;> simp [Orientation.character]
  rw [← Complex.ofReal_mul,← Complex.ofReal_one]
  exact congrArg Complex.ofReal ((congrArg (d.character p * ·) e).trans (Young.Cut.character_cancel d p))

theorem phase_one (uniform : ∀ i < q, g.sign (col i) = d) (b : g.Pending q 0)
    (τ : (colors x).Names) :
    (∑ c, (data s x).assign c * (if wire b = image ((colors x).relabel τ) ∘ wire c
      then (d.character ((colors x).relabel τ) : ℂ) else 0)) = (data s x).assign b := by
  let p := (colors x).relabel τ
  let z := Stream.recast (length x (Nat.zero_le q)).symm p
  have st := stable_shift (length x (Nat.zero_le q)).symm (names_fixed x τ)
  have h := weighted_action s x d uniform z st (fun f => if wire b = f then 1 else 0)
  have im : image z = image p := funext fun _ => image_recast _ _ _
  have cp : d.character z = d.character p := char_cast d _ _
  have eq : (∑ c, assignment s x c * (if wire b = image p ∘ wire c then 1 else 0)) =
      (d.character p : ℂ) * assignment s x b := by
    simpa [weighted,im,cp,(wire_injective _ _).eq_iff,mul_ite] using h
  have rule := congrArg (· * (d.character p : ℂ)) eq
  dsimp only at rule
  conv_rhs at rule => rw [mul_right_comm,char_sq,one_mul]
  simpa only [Finset.sum_mul,mul_assoc,ite_mul,one_mul,zero_mul] using rule


def multiplicity := ∏ i : Fin q, (old x i.val).factorial

/-- The two parities cancel on the entire old-slot stabilizer. -/
theorem matched_count (uniform : ∀ i < q, g.sign (col i) = d)
    (dense : u.Dense) (hb : u.assign b ≠ 0) :
    (data s x).matched d b = (multiplicity x : ℂ) * (data s x).assign b := by
  unfold Packet.matched
  have rule (c : g.Pending q 0) :
      (data s x).assign c * Packet.phaseAt (chain x 0) g.right d b c =
      ∑ τ : (colors x).Names, (data s x).assign c *
        (if wire b = image ((colors x).relabel τ) ∘ wire c
          then (d.character ((colors x).relabel τ) : ℂ) else 0) := by
    by_cases hc : (data s x).assign c = 0
    · simp [hc]
    rw [phase_count s x d dense hb hc,Finset.mul_sum]
  simp_rw [rule]
  rw [Finset.sum_comm]
  refine Eq.trans (b := ∑ _ : (colors x).Names, (data s x).assign b)
    (Finset.sum_congr rfl fun τ _ => phase_one s x d uniform b τ) ?_
  rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  exact congrArg (fun n : ℕ => (n : ℂ) * (data s x).assign b) (OldNames.number (runs x) rfl)

theorem collapsed (uniform : ∀ i < q, g.sign (col i) = d)
    (dense : u.Dense) {P : Fill g.left} {S : Fill g.right}
    (Q : Fill (chain x 0)) (point : u.Point Q P S b) :
    u.direct Q (data s x) =
      (data s x).rows Q P * (data s x).col Q S *
        ((multiplicity x : ℂ) * assignment s x b) := by
  have hb : u.assign b ≠ 0 := by rw [point.hits,Pi.single_eq_same];exact one_ne_zero
  rw [Packet.direct_signed _ _ d Q dense (data_signed s x d uniform),
    Packet.at_point _ _ _ _ point,matched_count s x d uniform dense hb]
  rfl

end Inbound
end Fourier.RectangleSchedule.Geometry
