import Fourier.StaircaseStripLines

/-!
# Computing the exact deletion probabilities from one compact mass table

Each interval contributes its two endpoints, even if it represents
many boxes. The self pole is omitted from the denominator. This also
covers a strip of one box or a single occupied interval.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Lines
open Finset FiniteExterior

variable {r k : ℕ} {B : Lines r} {w : Fin k → ℕ} (e : B.Lists w)

include e in
theorem Lists.partition {M : Type*} [CommMonoid M] (f : ℕ → M) :
    ∏ j, f (w j) = ∏ i : B.Active, ∏ t ∈ Ioc (B.lo i.val) (B.hi i.val), f t := by
  rw [← prod_image e.sorted.injective.injOn, prod_sigma' ]
  symm
  apply prod_bij (fun p _ => p.2)
  · rintro ⟨i,t⟩ h
    obtain ⟨l,u⟩ := mem_Ioc.mp (mem_sigma.mp h).2
    obtain ⟨j,hj⟩ := (e.range _).mpr ⟨i.val,l,u⟩
    exact mem_image.mpr ⟨j,mem_univ _,hj⟩
  · rintro ⟨i,t⟩ hi ⟨j,u⟩ hj eq
    change t = u at eq
    subst u
    obtain ⟨li,ui⟩ := mem_Ioc.mp (mem_sigma.mp hi).2
    obtain ⟨lj,uj⟩ := mem_Ioc.mp (mem_sigma.mp hj).2
    have ij : i = j := Subtype.ext (B.unique li ui lj uj)
    subst j
    rfl
  · intro t h
    obtain ⟨j,_,hj⟩ := mem_image.mp h
    obtain ⟨i,l,u⟩ := (e.range t).mp ⟨j,hj⟩
    exact ⟨⟨⟨i,l.trans_le u⟩,t⟩,mem_sigma.mpr ⟨mem_univ _,mem_Ioc.mpr ⟨l,u⟩⟩,rfl⟩
  · exact fun _ _ => rfl

private def den (x t : ℕ) : ℝ := if x = t then 1 else (x:ℝ)-t
private def frac (x t : ℕ) : ℝ := 1 + ((x:ℝ)-t)⁻¹

private theorem telescope {x y z : ℕ} (le : y ≤ z) (out : x < y ∨ z ≤ x) (ne : x ≠ y) :
    (∏ t ∈ Ioc y z, frac x t) * den x z = (x:ℝ)-y := by
  induction z,le using Nat.le_induction with
  | base => simp [den,ne]
  | succ z hz ih =>
    have prev : den x z = (x:ℝ) - z := if_neg (by omega)
    have step : frac x (z+1) * den x (z+1) = den x z := by
      rw [prev,frac,den]
      split
      · next h => rw [h]; simp
      · next h =>
        have d : (x:ℝ) - ↑(z+1) ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast h)
        rw [add_mul,one_mul,inv_mul_cancel₀ d,Nat.cast_succ]
        ring
    rw [prod_Ioc_succ_top hz,mul_assoc,step]
    exact ih (by omega)

variable (B) (a : Plan)

structure Fits : Prop where
  grid : ∀ j, B.hi j < 2^a.d
  capacity : r ≤ a.K

def square (ok : B.Fits a) : Fmm.Square a B.Active where
  x i := B.hi i.val
  y i := B.lo i.val
  order := {
    sorted := fun i _ h => Nat.cast_lt.mpr (i.property.trans (B.gap h))
    within := fun i => Nat.cast_lt.mpr i.property
    between := fun h => Nat.cast_lt.mpr (B.gap h) }
  x_grid i := ok.grid i.val
  y_grid i := i.property.trans (ok.grid _)
  cap := B.active_count.trans ok.capacity

variable {B a} (ok : B.Fits a)

theorem Lists.mass_eq (o : ℕ) (i : B.Active) :
    mass (labels o w) (e.rank i) = (B.square a ok).a i ^ 2 := by
  rw [mass,(B.square a ok).a_sq]
  have point (l : Fin k) :
      1 + (labels o w (e.rank i) - labels o w l)⁻¹ = frac (B.hi i.val) (w l) := by
    rw [labels,labels,e.at_rank,frac,sub_sub_sub_cancel_right]
  simp_rw [point]
  rw [e.partition]
  change _ = (∏ j : B.Active, ((B.hi i.val:ℝ)-B.lo j.val)) /
    ∏ j ∈ univ.erase i, ((B.hi i.val:ℝ) - B.hi j.val)
  have ne (j : B.Active) (h : j ≠ i) : B.hi i.val ≠ B.hi j.val :=
    B.mono.injective.ne (fun e => h (Subtype.ext e.symm))
  have nz : (∏ j ∈ univ.erase i, ((B.hi i.val:ℝ) - B.hi j.val)) ≠ 0 :=
    prod_ne_zero_iff.mpr fun j hj => sub_ne_zero.mpr
      ((Nat.cast_injective (R := ℝ)).ne (ne j (ne_of_mem_erase hj)))
  apply (eq_div_iff nz).mpr
  have d : (∏ j : B.Active, den (B.hi i.val) (B.hi j.val)) =
      ∏ j ∈ univ.erase i, ((B.hi i.val:ℝ) - B.hi j.val) := by
    rw [← mul_prod_erase _ _ (mem_univ i),show den (B.hi i.val) (B.hi i.val) = 1 by simp [den],
      one_mul]
    exact prod_congr rfl fun j hj => if_neg (ne j (ne_of_mem_erase hj))
  rw [← d,← prod_mul_distrib]
  refine prod_congr rfl fun j _ => ?_
  rcases lt_trichotomy i.val j.val with l|eq|g
  · exact telescope j.property.le (Or.inl (B.gap l)) (B.gap l).ne
  · rw [eq]
    exact telescope j.property.le (Or.inr le_rfl) j.property.ne'
  · have gt := B.mono g
    exact telescope j.property.le (Or.inr gt.le) (j.property.trans gt).ne'

theorem Lists.total_sq {z : Fin (k+1) → ℕ} (f : B.Lists z) :
    ∑ i : B.Active, (B.square a ok).a i ^ 2 = (k:ℝ)+1 := by
  rw [← total (f.spaced 0)]
  exact Fintype.sum_of_injective _ f.rank_injective _ _ (f.unavailable 0)
    (fun i => (f.mass_eq ok 0 i).symm)

end Fourier.Staircase.Peel.Lines
