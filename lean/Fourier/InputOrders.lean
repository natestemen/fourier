import Fourier.InputStrip

/-!
# Star placement and the old tableau

A presented input order is a placement of the optional star and a
standard extension of the lower tableau. The order of the remaining
slots is preserved. For the antisymmetric strip the star contributes
the parity of the letters to its right. For the symmetric strip all
placements have the same phase.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip

open Strip Young Young.StripSeed Equiv Triangular StarShuffle

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}

inductive Placement (k : ℕ) : ℕ → Type
  | plain : Placement k k
  | star (t : Fin (k+1)) : Placement k (k+1)

namespace Placement

def perm : {h : ℕ} → Placement k h → Perm (Fin k) → Perm (Fin h)
  | _, .plain, σ => σ
  | _, .star t, σ => shuffle t σ

def slot : {h : ℕ} → Placement k h → Fin k → Fin h
  | _, .plain, i => i
  | _, .star t, i => t.succAbove i

def weight (d : Orientation) : {h : ℕ} → Placement k h → ℝ
  | _, .plain => 1
  | _, .star t => d.phase ^ (k - t.val) / Real.sqrt ((k : ℝ) + 1)

theorem slot_mono (p : Placement k h) : StrictMono p.slot := by
  cases p
  · exact strictMono_id
  · exact Fin.strictMono_succAbove _

theorem injective :
    Function.Injective (fun p : Placement k h × Perm (Fin k) => p.1.perm p.2) := by
  rintro ⟨p,σ⟩ ⟨q,τ⟩ he
  cases p <;> cases q
  · exact Prod.ext rfl he
  · rename_i t u
    have eq : (t,σ) = (u,τ) := (StarShuffle.split k).injective he
    cases eq
    rfl

theorem surjective (size : h = k ∨ h = k+1) (ρ : Perm (Fin h)) :
    ∃ (p : Placement k h) (σ : Perm (Fin k)), p.perm σ = ρ := by
  rcases size with rfl | rfl
  · exact ⟨.plain,ρ,rfl⟩
  · obtain ⟨⟨t,σ⟩,e⟩ := (StarShuffle.split k).surjective ρ
    exact ⟨.star t,σ,e⟩

end Placement

def weight : (s : Orientation) → (Fin h → Option ℝ) → Perm (Fin h) → ℝ
  | .horizontal, p, σ => source p σ
  | .vertical, p, σ => oldRoot p σ / Real.sqrt (h.factorial : ℝ)

private theorem no_star_legal {x : Fin k → ℝ} (sep : Separated x) (σ : Perm (Fin k)) :
    OldLegal (some ∘ x) σ ↔ Legal (x ∘ σ) := by
  constructor
  · intro ok i j hij
    rcases sep _ _ (σ.injective.ne hij.ne) with h | h
    · exact Or.inl h
    · refine Or.inr (lt_of_le_of_ne h ?_)
      intro e
      change 1 = x (σ j) - x (σ i) at e
      exact ok i j _ hij rfl (congrArg some (by linarith : x (σ j) = x (σ i) + 1))
  · intro l i j y hij hi hj
    have e : x (σ i) = y := Option.some.inj hi
    have f : x (σ j) = y+1 := Option.some.inj hj
    have h := l i j hij
    simp only [Function.comp_apply,e,f] at h
    rcases h with h|h <;> linarith

private theorem with_star_legal (x : Fin k → ℝ) (t : Fin (k+1)) (σ : Perm (Fin k)) :
    OldLegal (withStar x) (shuffle t σ) ↔ OldLegal (some ∘ x) σ := by
  constructor
  · intro ok i j y hij hi hj
    exact ok _ _ y (Fin.succAbove_lt_succAbove_iff.mpr hij)
      ((withStar_old x t σ i).trans hi) ((withStar_old x t σ j).trans hj)
  · intro ok i j y hij hi hj
    have ni : i ≠ t := by rintro rfl; rw [withStar_star] at hi; contradiction
    have nj : j ≠ t := by rintro rfl; rw [withStar_star] at hj; contradiction
    obtain ⟨a,rfl⟩ := Fin.exists_succAbove_eq ni
    obtain ⟨b,rfl⟩ := Fin.exists_succAbove_eq nj
    rw [withStar_old] at hi hj
    exact ok a b y (Fin.succAbove_lt_succAbove_iff.mp hij) hi hj

variable (c : Compatible (orient s R) (orient s S)) (P : (nodes c).table.normalized.In h)
  (len : R.card = (lower c P).card + k) (p : Placement k h) (σ : Perm (Fin k))

theorem legal :
    OldLegal ((nodes c).table.normalized.cols P) (p.perm σ) ↔
      Legal ((valid c P).labels len ∘ σ) := by
  cases p with
  | plain =>
    rw [ordinary c P len]
    exact no_star_legal ((valid c P).separated len) σ
  | star t =>
    rw [starred c P len, Placement.perm,with_star_legal]
    exact no_star_legal ((valid c P).separated len) σ

theorem input_weight :
    weight s ((nodes c).table.normalized.cols P) (p.perm σ) =
      p.weight (dualSign s) * (dualSign s).coeff ((valid c P).labels len) σ := by
  cases p with
  | plain =>
    rw [ordinary c P len,Placement.weight,one_mul,Placement.perm]
    cases s
    · simp [weight,dualSign,Orientation.coeff,H,oldRoot,root,oldFactor,factor]
    · exact no_star _ _
  | star t =>
    rw [starred c P len,Placement.weight,Placement.perm]
    cases s
    · rw [weight,old_root,Nat.factorial_succ,Nat.cast_mul,Nat.cast_succ,
        Real.sqrt_mul (by positivity)]
      simp only [dualSign,Orientation.phase,one_pow,Orientation.coeff,H]
      simp only [div_eq_mul_inv,mul_inv_rev]
      ring
    · rw [weight,source_shuffle]
      simp only [dualSign,Orientation.phase,Orientation.coeff]
      ring

theorem slot_content (i : Fin k) :
    (nodes c).table.normalized.cols P (p.perm σ (p.slot i)) =
      some ((valid c P).labels len (σ i)) := by
  cases p with
  | plain => rw [ordinary c P len]; rfl
  | star t => rw [starred c P len]; exact withStar_old _ _ _ _


theorem active_iff (j : Fin h) (x : ℝ) :
    (∃ i, p.slot i = j ∧ (valid c P).labels len (σ i) = x) ↔
      (nodes c).table.normalized.cols P (p.perm σ j) = some x := by
  constructor
  · rintro ⟨i,rfl,rfl⟩
    exact slot_content c P len p σ i
  · intro hx
    have hex : ∃ i, p.slot i = j := by
      cases p with
      | plain => exact ⟨j,rfl⟩
      | star t =>
        have ne : j ≠ t := by
          rintro rfl
          rw [starred c P len,Placement.perm,withStar_star] at hx
          contradiction
        exact Fin.exists_succAbove_eq ne
    obtain ⟨i,rfl⟩ := hex
    refine ⟨i,rfl,?_⟩
    exact Option.some.inj ((slot_content c P len p σ i).symm.trans hx)

namespace Placement

def count : {h : ℕ} → Placement k h → ℕ → ℕ
  | _, .plain, t => min k t
  | _, .star u, t => min k (t - if u.val < t then 1 else 0)

@[simp] theorem count_zero : p.count 0 = 0 := by cases p <;> simp [count]

@[simp] theorem count_full : p.count h = k := by
  cases p <;> simp [count]
  split <;> omega

theorem slot_lt_iff (i : Fin k) (t : ℕ) : (p.slot i).val < t ↔ i.val < p.count t := by
  cases p
  · simp [count,slot,i.isLt]
  · simp only [count,slot,Fin.succAbove,Fin.lt_def,Fin.val_castSucc]
    split_ifs <;> simp only [Fin.val_castSucc,Fin.val_succ] <;> omega

theorem count_slot (i : Fin k) : p.count (p.slot i).val = i.val := by
  cases p
  · simp [count,slot,i.isLt.le]
  · simp only [count,slot,Fin.succAbove,Fin.lt_def,Fin.val_castSucc]
    split_ifs <;> simp only [Fin.val_castSucc,Fin.val_succ] at * <;> omega

theorem count_le (t : ℕ) : p.count t ≤ k := by
  cases p <;> exact min_le_left _ _

theorem count_next (i : Fin k) : p.count ((p.slot i).val+1) = i.val+1 := by
  have lo := (p.slot_lt_iff i ((p.slot i).val+1)).mp (Nat.lt_succ_self _)
  apply le_antisymm _ lo
  by_contra! bad
  let j : Fin k := ⟨i.val+1,lt_of_lt_of_le bad (p.count_le _)⟩
  have t := (p.slot_lt_iff j ((p.slot i).val+1)).mpr bad
  have gt := p.slot_mono (show i < j from Nat.lt_succ_self _)
  omega

theorem count_idle (j : Fin h) (missing : ∀ i, p.slot i ≠ j) :
    p.count (j.val+1) = p.count j.val := by
  have e (i : Fin k) : i.val < p.count (j.val+1) ↔ i.val < p.count j.val := by
    rw [← p.slot_lt_iff, ← p.slot_lt_iff]
    have ne := missing i
    omega
  rcases lt_trichotomy (p.count (j.val+1)) (p.count j.val) with lt|eq|gt
  · exact ((lt_irrefl _) ((e ⟨_,lt_of_lt_of_le lt (p.count_le _)⟩).mpr lt)).elim
  · exact eq
  · exact ((lt_irrefl _) ((e ⟨_,lt_of_lt_of_le gt (p.count_le _)⟩).mp gt)).elim

end Placement

end Fourier.DiagramWindow.InputStrip
