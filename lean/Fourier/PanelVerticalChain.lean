import Fourier.PanelVerticalStep

/-!
# Exact transpose phase of a normalized chain of horizontal strips

The right hand side uses the physical vertical strips on the transposed
diagrams, with the actual transposed old tableau. Both direction changes
are measured relative to the same original vertical word.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents DiagramWindow Strip StripSeed SignedInduction TransposeBranch
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Edge

variable {d m n k r : ℕ} {D : Shape d} {A : Shape m} {B : Shape n}
  {g : Geometry} {F : ℕ → YoungDiagram}

private theorem insert {s t : Orientation} (len : n = m+k) (le : d ≤ m)
    (hs : s = .horizontal) (ht : t = .vertical)
    (v : Valid s A.val B.val) (u : Valid t (shape A).val (shape B).val)
    (T : Tableau D) (z : Tableau A → ℂ) (zt : Tableau (shape A) → ℂ) (p : ℂ)
    (old : Based T z) (ih : ∀ X, phase d (tableaux A X) * zt (tableaux A X) = p * z X)
    (U : Tableau B) :
    phase d (tableaux B U) * ColumnInput.extend len u zt (tableaux B U) =
      p * step D.val A.val B.val * ColumnInput.extend len v z U := by
  subst s t
  exact lift_step len le v u T z zt p old ih U

theorem chain_forward (T : Tableau D)
    (base : F 0 = D.val) (top : B.val = F r)
    (ok : ∀ i < r, Valid (g.sign (row i)) (F i) (F (i+1)))
    (pos : ∀ i < r, g.sign (row i) = .horizontal) (U : Tableau B) :
    phase d (tableaux B U) *
        (dual g).chainAmp (transpose F) r (point (tableaux D T)) (tableaux B U) =
      chain F r * g.chainAmp F r (point T) U := by
  induction r generalizing n with
  | zero =>
    have eq : B.val = D.val := top.trans base
    have sz : n = d := B.property.symm.trans ((congrArg YoungDiagram.card eq).trans D.property)
    subst n
    obtain rfl : B = D := Subtype.ext eq
    have one : phase d (tableaux B U) = 1 :=
      Finset.prod_eq_one fun i _ => Finset.prod_eq_one fun _ _ => by
        rw [factor,if_neg (fun h => (not_le.mpr i.isLt) h.1)]
    have tt : (shape B).val = transpose F 0 := congrArg YoungDiagram.transpose top
    rw [one,chain,chainAmp,chainAmp,rowWave,rowWave,if_pos tt,if_pos top,
      ← tt,← top,(shape B).property,B.property,origin_eq _ _ le_rfl,origin_eq _ _ le_rfl,
      take_full,take_full]
    simp [point]
  | succ r ih =>
    let K : Shape (F r).card := ⟨F r,rfl⟩
    have v : Valid (g.sign (row r)) K.val B.val := by rw [top];exact ok _ (by omega)
    have hs := pos r (by omega)
    have ht : (dual g).sign (row r) = .vertical := by rw [dual];simp [hs,dualSign]
    have u : Valid ((dual g).sign (row r)) (shape K).val (shape B).val := by
      rw [ht]
      rw [hs] at v
      exact TransposeBranch.vertical v
    have le : (F r).card ≤ n := (size_le v.le).trans_eq B.property
    have low (i : ℕ) (hi : i ≤ r) : d ≤ (F i).card := by
      induction i with
      | zero => rw [base,D.property]
      | succ i h => exact (h (by omega)).trans (size_le (ok i (by omega)).le)
    have len := (Nat.add_sub_of_le le).symm
    have tip : (shape B).val = transpose F (r+1) := congrArg YoungDiagram.transpose top
    have lt : (transpose F 0).card ≤ (F r).card := by
      rw [transpose,card_transpose,base,D.property]
      exact low _ le_rfl
    have ld : (F 0).card ≤ (F r).card := by rw [base,D.property];exact low _ le_rfl
    rw [chain_extend (A := shape K) (dual g) (transpose F) r _ _ len u rfl tip lt,
      chain_extend (A := K) g F r _ _ len v rfl top ld,chain,
      show step (F 0) (F r) (F (r+1)) = step D.val K.val B.val by rw [base,top]]
    exact insert len (low _ le_rfl) hs ht v u T _ _ _ (point_based T _ _ _ base (low _ le_rfl))
      (ih (B := K) rfl (fun i h => ok i (by omega)) (fun i h => pos i (by omega))) U

theorem chain_backward (T : Tableau D)
    (base : F 0 = D.val) (top : B.val = F r)
    (ok : ∀ i < r, Valid (g.sign (row i)) (F i) (F (i+1)))
    (pos : ∀ i < r, g.sign (row i) = .horizontal) :
    backward d B (g.chainAmp F r (point T)) =
      chain F r • (dual g).chainAmp (transpose F) r (point (tableaux D T)) := by
  let u : Tableau (shape B) → ℂ := (dual g).chainAmp (transpose F) r (point (tableaux D T))
  have e : forward d B u = chain F r • g.chainAmp F r (point T) :=
    funext (chain_forward T base top ok pos)
  have eq := backward_forward (d := d) u
  rw [e] at eq
  funext S
  have h := congrFun eq S
  simp only [backward,Pi.smul_apply,smul_eq_mul] at h ⊢
  rw [← show u S = (dual g).chainAmp (transpose F) r (point (tableaux D T)) S from rfl,← h]
  rw [mul_left_comm (phase d S) (chain F r),← mul_assoc,← sq,chain_sq,one_mul]

end Fourier.Young.Cut.Panel.Gauge
