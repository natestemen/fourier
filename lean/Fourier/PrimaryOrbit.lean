import Fourier.PrimaryCuts

/-!
# Cancellation of the old column labels under panel motion

The destination assignment has the column character. Its support is
closed under old labels with a common column, so all of its cuts are
preserved by the unique relative permutation. Contracting that
permutation leaves one evaluation and the number of old labelings.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young UnitGrid Young.Cut.Panel Edge Strip Packet
variable {r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)
  (d : Orientation) (signs : ∀ i < q, g.sign (col i) = d)
  {b c : g.Pending q 0}

include signs in
theorem label_rule (τ : (colors x).Names)
    (eq : wire b = image ((colors x).relabel τ) ∘ wire c) :
    (data s x).assign b =
      (data s x).assign c * (d.character ((colors x).relabel τ) : ℂ) := by
  erw [← phase_one s x d signs b τ,Fintype.sum_eq_single c,if_pos eq]
  intro t ne
  erw [if_neg,mul_zero]
  intro he
  exact ne (wire_injective _ _ (funext fun i =>
    image_injective _ (congrFun (he.symm.trans eq) i)))

include signs in
theorem label_nonzero (hc : (data s x).assign c ≠ 0) (τ : (colors x).Names)
    (eq : wire b = image ((colors x).relabel τ) ∘ wire c) : (data s x).assign b ≠ 0 := by
  rw [label_rule s x d signs τ eq]
  refine mul_ne_zero hc (Complex.ofReal_ne_zero.mpr ?_)
  have h := Young.Cut.character_cancel d ((colors x).relabel τ)
  exact left_ne_zero_of_mul (h.trans_ne one_ne_zero)

include signs in
theorem signed_relative (hc : (data s x).assign c ≠ 0) (τ : (colors x).Names)
    (eq : wire b = image ((colors x).relabel τ) ∘ wire c) (Q : Fill (chain x 0)) :
    (data s x).transfer Q ((colors x).relabel τ) =
      (d.character ((colors x).relabel τ) : ℂ) • (data s x).col Q := by
  have hb := label_nonzero s x d signs hc τ eq
  apply data_signed s x d signs _ ((colors x).fixed τ)
  intro i m _ _ _ cut t ht
  obtain ⟨j,hj⟩ := image_surjective (Young.Cut.base c) t
  let p := (colors x).relabel τ
  have e : wire b j = image p t := (congrFun eq j).trans (congrArg (image p) hj)
  have h : wire b j < g.right.card := e.trans_lt
    ((image_lt p (ht.trans_eq (data s x).size)).trans_eq (data s x).size.symm)
  have f := (cut _ hb j h).trans (cut _ hc j (hj.trans_lt ht)).symm
  erw [e,show wire c j = t from hj] at f
  exact f

variable (u : Packet g.left g.right (chain x 0) (g.rest q 0)) (Q : Fill (chain x 0))

include signs in
theorem shared_link (hb : Tests g.right g.rank q b) (c : g.Pending q 0) :
    (data s x).assign c * u.link Q (data s x) b c =
      ∑ τ : (colors x).Names, u.columnProduct (data s x) Q *
        ((data s x).assign c * if wire b = image ((colors x).relabel τ) ∘ wire c
          then (d.character ((colors x).relabel τ) : ℂ) else 0) := by
  by_cases hc : (data s x).assign c = 0
  · simp [hc]
  by_cases rel : ∃ p, Relative (chain x 0) g.right b c p
  · obtain ⟨p,hp⟩ := rel
    obtain ⟨τ,e⟩ := OldNames.complete (runs x) rfl (relative_shared s x hb hc hp)
    change (colors x).relabel τ = p at e
    subst p
    erw [Fintype.sum_eq_single τ]
    · erw [if_pos hp.2,link_at _ _ _ hp,colProduct,signed_relative s x d signs hc τ hp.2,
        columnProduct,Finset.mul_sum,Finset.sum_mul]
      refine Finset.sum_congr rfl fun _ _ => ?_
      rw [Pi.smul_apply,smul_eq_mul];ring
    intro σ ne
    have off : wire b ≠ image ((colors x).relabel σ) ∘ wire c := by
      intro h
      have hz : Relative (chain x 0) g.right b c ((colors x).relabel σ) :=
        ⟨(colors x).fixed _,h⟩
      exact ne (OldNames.injective (runs x) rfl (hz.unique hp))
    erw [if_neg off,mul_zero,mul_zero]
  · rw [link,dif_neg rel,mul_zero]
    symm
    refine Finset.sum_eq_zero fun τ _ => ?_
    erw [if_neg (fun e => rel ⟨_,(colors x).fixed τ,e⟩),mul_zero,mul_zero]

include signs in
theorem shared_sum (hb : Tests g.right g.rank q b) :
    (∑ c, (data s x).assign c * u.link Q (data s x) b c) =
      u.columnProduct (data s x) Q * ((multiplicity x : ℂ) * (data s x).assign b) := by
  simp_rw [shared_link s x d signs u Q hb]
  rw [Finset.sum_comm]
  refine Eq.trans (b := ∑ _ : (colors x).Names,
    u.columnProduct (data s x) Q * (data s x).assign b) ?_ ?_
  · apply Finset.sum_congr rfl
    intro τ _
    rw [← Finset.mul_sum]
    exact congrArg (_ * ·) (phase_one s x d signs b τ)
  rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,mul_left_comm]
  exact congrArg (fun n : ℕ => u.columnProduct (data s x) Q * (n * (data s x).assign b))
    (OldNames.number (runs x) rfl)

end Fourier.RectangleSchedule.Geometry.Inbound
