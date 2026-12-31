import Fourier.StaircaseStripRecord

/-!
# Signed endpoint sampling on the concrete strip register
-/

noncomputable section
namespace Fourier.Staircase.Peel.Signed
open CliffordT CliffordT.Synthesis CliffordT.Rotation FiniteExterior Strip

variable (a : Plan) (b r : ℕ)

abbrev front := Record.size b r a.d
abbrev data := front a b r + Device.extent a + (plan a).d
abbrev wires := Device.wires a (front a b r)

def old (j : Fin (front a b r)) : Fin (data a b r) :=
  (j.castAdd (Device.extent a)).castAdd (plan a).d

def bus : Sign.Bus (data a b r) r a.d where
  z := old a b r (Record.modeWire b r a.d 0)
  s := old a b r (Record.modeWire b r a.d 1)
  lo i := old a b r (Record.lo b r a.d i 0)
  hi i := old a b r ∘ Record.hi b r a.d i
  next := Fin.natAdd (front a b r+Device.extent a)

def phase : Circuit (wires a b r) := (bus a b r).circuit (Sign.enough a)
def circuit (K : Routine) := Device.word a (front a b r) K ++ phase a b r
def ideal : Unitary (wires a b r) :=
  (Device.target (Record.decode a b r)).trans (eval (phase a b r))

theorem after {n : ℕ} {g : Circuit n} {U : Unitary n} {δ η : ℝ} (f : Circuit n)
    (h : Switch.Close g U δ) (small : δ ≤ η) :
    Switch.Close (g ++ f) (U.trans (eval f)) η := by
  intro ψ
  rw [eval_append,LinearIsometryEquiv.trans_apply,(eval f).isometry.dist_eq]
  exact (h ψ).trans (mul_le_mul_of_nonneg_right small (norm_nonneg _))

theorem close (K : Routine) : Switch.Close (circuit a b r K) (ideal a b r) (tol a.r) :=
  after (phase a b r) (Device.close K (Record.decode a b r)) (Device.precision a)

theorem price (K : Routine) :
    (circuit a b r K).length ≤ 10^25*(K.factor+1)*a.K*(plan a).D^6 +
      (r*(30*Sign.Ports.size a.d+1)+31) := by
  rw [circuit,List.length_append]
  exact Nat.add_le_add (Device.gates a K _) ((bus a b r).price _)

variable {a b r} (D : Stock a r) (p : Bits b) (s : Orientation)
    (i : D.lines.Active) (v : Bits (plan a).d)

def input : Bits (data a b r) :=
  Fin.append (Fin.append (Record.bits D p s) D.start) v

def live := Device.frame (Record.bits D p s) v D.start

theorem original (j : Fin (front a b r)) :
    input D p s v (old a b r j) = Record.bits D p s j := by
  rw [input,old,Fin.append_left,Fin.append_left]

theorem prepared :
    (bus a b r).Ready (input D p s (D.upper i.val)) s D.lines i := by
  constructor
  · exact (original D p s (D.upper i.val) (Record.modeWire b r a.d 0)).trans (Record.at_mode D p s 0)
  · exact (original D p s (D.upper i.val) (Record.modeWire b r a.d 1)).trans (Record.at_mode D p s 1)
  · intro j
    refine (original D p s (D.upper i.val) (Record.lo b r a.d j 0)).trans ((congrFun (Record.at_lo D p s j) 0).trans ?_)
    simp [Stock.lower,Stock.raise,Digit.binary]
  · intro j
    exact (funext fun l => original D p s (D.upper i.val) (Record.hi b r a.d j l)).trans
      (Record.at_hi D p s j)
  · have tail (c d : ℕ) (x : Bits c) (y : Bits d) : Fin.append x y ∘ Fin.natAdd c = y :=
      funext fun j => Fin.append_right x y j
    exact tail _ (plan a).d (Fin.append (Record.bits D p s) D.start) (D.upper i.val)
  · exact D.fits.grid

variable {k : ℕ} {w : Fin (k+1) → ℕ} (z : D.lines.Lists w)

theorem parity :
    eval (phase a b r) (live D p s (D.upper i.val)) =
      ((s.phase ^ (z.rank i).val : ℝ) : ℂ) • live D p s (D.upper i.val) :=
  (bus a b r).correct (Sign.enough a) _ s i (prepared D p s i) z

theorem emit (K : Routine) (o : ℕ) :
    ideal a b r (live D p s (fun _ => false)) =
      ∑ j : D.lines.Active, (coefficient s (Lines.labels o w) (z.rank j) : ℂ) •
        live D p s (D.upper j.val) := by
  have h₀ := Device.emit (Record.decode a b r) D (Record.bits D p s) K (Record.name D p s) z o
  have eq : Device.label D = fun i => D.upper i.val := rfl
  rw [eq] at h₀
  unfold live
  rw [ideal,LinearIsometryEquiv.trans_apply,h₀,map_sum]
  apply Finset.sum_congr rfl
  intro j _
  have par := parity D p s j z
  unfold live at par
  rw [map_smul,par,smul_smul,mul_comm,coefficient,Complex.ofReal_mul]

end Fourier.Staircase.Peel.Signed
