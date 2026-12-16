import Fourier.FmmTreeCalibration
import Fourier.FmmTransduction

/-!
# A reversible integer gap and sign for the Cauchy transduction

Two unsigned subtractors and two bitwise selectors suffice. The final
column marker overrides the distance with one. Its stored coordinate is
zero, so the ordinary unsigned comparison already gives its positive
sign. When disabled, the sign bit is forced to zero as well.
-/

namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Arithmetic.Cordic
open FiniteExterior

namespace GapTape
variable {n k d : ℕ}

def diffEnd (k d : ℕ) := k+5*d+5*d+3*d
def endAt (k d : ℕ) := diffEnd k d+3*(d+1)+1

theorem diff_ge (k d : ℕ) : k ≤ diffEnd k d := by unfold diffEnd; omega
theorem ge (k d : ℕ) : k ≤ endAt k d := by unfold endAt diffEnd; omega

variable (P : Program n k) (z one : Fin (n+k)) (u v : Word d (n+k))

def absolute : Result n (diffEnd k d) d :=
  let s := ripple true P z d u v
  let e := Nat.le_add_right k (5*d)
  let t := ripple true s.program (lift e z) d (lift e ∘ v) (lift e ∘ u)
  let f := Nat.le_add_right (k+5*d) (5*d)
  let m := selectWord t.program (lift f s.flag) d t.digits (lift f ∘ s.digits)
  ⟨m.program,m.digits,lift (f.trans (Nat.le_add_right _ (3*d))) s.flag⟩

theorem abs_keeps : Keeps P (absolute P z u v).program := by
  exact ((ripple_keeps true P z u v).trans (ripple_keeps _ _ _ _ _)
    (Nat.le_add_right k (5*d))).trans (select_keeps _ _ _ _) (by omega)

theorem abs_correct (x : Bits n) (hz : P.values x z = false) :
    (absolute P z u v).low x = distance (read P u x) (some (read P v x)) ∧
    (absolute P z u v).program.values x (absolute P z u v).flag =
      decide (read P u x < read P v x) := by
  let s := ripple true P z d u v
  let e := Nat.le_add_right k (5*d)
  let t := ripple true s.program (lift e z) d (lift e ∘ v) (lift e ∘ u)
  let f := Nat.le_add_right (k+5*d) (5*d)
  have ks : Keeps P s.program := ripple_keeps _ _ _ _ _
  have kt : Keeps s.program t.program := ripple_keeps _ _ _ _ _
  have kh : Keeps t.program (absolute P z u v).program := select_keeps _ _ _ _
  have sign : s.program.values x s.flag = decide (read P u x < read P v x) :=
    borrow_lt _ _ _ _ _ hz
  refine ⟨?_,((kt.trans kh f).use (f.trans (Nat.le_add_right _ (3*d))) x _).trans sign⟩
  refine (select_read t.program (lift f s.flag) t.digits (lift f ∘ s.digits) x).trans ?_
  rw [kt.use,sign,kt.read,distance]
  have a := ripple_sub P z u v x
  have b := ripple_sub s.program (lift e z) (lift e ∘ v) (lift e ∘ u) x
  have flip : t.program.values x t.flag = decide (read P v x < read P u x) := by
    refine (borrow_lt s.program (lift e z) (lift e ∘ v) (lift e ∘ u) x
      ((ks.use e x _).trans hz)).trans ?_
    rw [ks.read,ks.read]
  change read P u x + 2^d * (s.program.values x s.flag).toNat =
    read s.program s.digits x + read P v x + (P.values x z).toNat at a
  change read s.program (lift e ∘ v) x + 2^d * (t.program.values x t.flag).toNat =
    read t.program t.digits x + read s.program (lift e ∘ u) x +
    (s.program.values x (lift e z)).toNat at b
  rw [ks.read,ks.read,ks.use,flip,hz] at b
  rw [sign,hz] at a
  by_cases c : read P u x < read P v x
  · have g := not_lt.mpr c.le
    simp [g,c] at b ⊢
    omega
  · simp [c] at a ⊢
    omega

variable (active : Fin (n+k)) (row col : Word (d+1) (n+k))

def finish : Result n (endAt k d) (d+1) :=
  let s := absolute P z (row ∘ Fin.castSucc) (col ∘ Fin.castSucc)
  let e := diff_ge k d
  let u := selectWord s.program (lift e (col (Fin.last d))) (d+1)
    (lift e ∘ literal z one (d+1) 1)
    (Operands.pad (lift e z) s.digits (Nat.le_succ _))
  let h := Nat.le_add_right (diffEnd k d) (3*(d+1))
  let q := u.program.snoc (.and (lift (e.trans h) active) (lift h s.flag))
  ⟨q,fun i => (u.digits i).castSucc,Fin.last _⟩

theorem finish_keeps : Keeps P (finish P z one active row col).program :=
  ((abs_keeps P z _ _).trans (select_keeps _ _ _ _) (diff_ge _ _)).trans
    (keeps_snoc _ _) ((diff_ge _ _).trans (Nat.le_add_right _ _))

theorem finish_correct (x : Bits n) (hz : P.values x z = false) (ho : P.values x one = true) :
    let a := read P (row ∘ Fin.castSucc) x
    let b := read P (col ∘ Fin.castSucc) x
    let r := finish P z one active row col
    r.low x = (if P.values x (col (Fin.last d)) then 1 else distance a (some b)) ∧
    r.program.values x r.flag = (P.values x active && decide (a < b)) := by
  let s := absolute P z (row ∘ Fin.castSucc) (col ∘ Fin.castSucc)
  let e := diff_ge k d
  let u := selectWord s.program (lift e (col (Fin.last d))) (d+1)
    (lift e ∘ literal z one (d+1) 1)
    (Operands.pad (lift e z) s.digits (Nat.le_succ _))
  let h := Nat.le_add_right (diffEnd k d) (3*(d+1))
  let op : Op (n+(diffEnd k d+3*(d+1))) := .and (lift (e.trans h) active) (lift h s.flag)
  have ks : Keeps P s.program := abs_keeps _ _ _ _
  have ku : Keeps s.program u.program := select_keeps _ _ _ _
  have comp := abs_correct P z (row ∘ Fin.castSucc) (col ∘ Fin.castSucc) x hz
  constructor
  · have ho' := read_literal P z one x hz ho (d+1) 1 (Nat.one_lt_two_pow (by omega))
    refine Eq.trans (show _ = u.number x from congrArg value
      (funext fun j => keeps_snoc u.program op x (u.digits j) _ rfl)) ?_
    rw [show u = _ from rfl,select_read,ks.use,ks.read,ho',
      Operands.pad_read _ _ _ _ _ ((ks.use e x _).trans hz)]
    exact congrArg (fun a => if P.values x (col (Fin.last d)) then 1 else a) comp.1
  · refine (Program.values_new u.program op x).trans ?_
    change (u.program.values x (lift (e.trans h) active) && u.program.values x (lift h s.flag)) = _
    rw [(ks.trans ku e).use,ku.use]
    exact congrArg (P.values x active && ·) comp.2

theorem negative {t : Tag d} {i : ℕ} {j : Option ℕ} (h : Tag.Link t i j) :
    decide (i < j.getD 0) = Tag.negative t := by
  rcases t with _|(u|b) <;> cases j <;> simp only [Tag.Link] at h <;> try contradiction
  · simp [Tag.negative]
  · cases u <;> simp [Tag.negative,Near] at h ⊢ <;> omega
  · simp only [Option.getD_some,Tag.negative]
    apply Bool.eq_iff_iff.mpr
    rw [decide_eq_true_eq,b.orientation h]

end GapTape
end Fourier.Fmm
