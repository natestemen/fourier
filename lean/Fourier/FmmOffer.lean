import Fourier.FmmBinding

/-!
# One transduction job after the shared gathers

The exposed payload contains the two exact integer operands used by
the probability compiler, the enable bit and the postselection sign.
No geometry test is used on arbitrary raw data. The formula for those
words gives a definite total extension outside occupied labels.
-/

namespace Fourier.Fmm.Offer
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior Compare
variable {a : Plan} {m l : ℕ}
def width (a : Plan) := 2*Operands.digits a + 2*Operands.digits a + 1 + 1

def pack {α : Type} {b : ℕ} (num den : Fin b → α) (act neg : α) : Fin (b+b+1+1) → α :=
  Fin.append (Fin.append (Fin.append num den) (fun _ => act)) (fun _ => neg)

structure Token where
  numerator : ℕ
  denominator : ℕ
  active : Bool
  negative : Bool

def Token.bits (a : Plan) (v : Token) : Bits (width a) :=
  pack (Digit.binary (2*Operands.digits a) v.numerator)
    (Digit.binary (2*Operands.digits a) v.denominator) v.active v.negative

structure Request (d : ℕ) where
  row : Bits (d+1)
  col : Bits (d+1)
  slot : ℕ
  enabled : Bool

def form (a : Plan) (row col : Bits (a.d+1)) (enabled : Bool) (r c : ℕ) : Token :=
  let u := value (row ∘ Fin.castSucc)
  let v := value (col ∘ Fin.castSucc)
  ⟨top a r c,bottom a (if col (Fin.last a.d) then 1 else distance u (some v)),enabled,
    enabled && decide (u < v)⟩

structure Terms (a : Plan) (m l : ℕ) where
  P : Program m l
  z : Fin (m+l)
  one : Fin (m+l)
  row : Word (a.d+1) (m+l)
  col : Word (a.d+1) (m+l)
  active : Fin (m+l)
  r : Word a.R (m+l)
  c : Word a.R (m+l)

namespace Terms
variable (v : Terms a m l)

def gap := GapTape.finish v.P v.z v.one v.active v.row v.col

def port : Port a m (GapTape.endAt l a.d) :=
  let e := GapTape.ge l a.d
  ⟨v.gap.program,lift e v.active,v.gap.flag,lift e ∘ v.r,lift e ∘ v.c,v.gap.digits⟩

def last (a : Plan) (l : ℕ) := Port.endAt a (GapTape.endAt l a.d)

theorem ge (a : Plan) (l : ℕ) : l ≤ last a l := (GapTape.ge _ _).trans Port.enough

theorem price (a : Plan) (l : ℕ) : last a l ≤ l + (16*a.d + 6 + 50*(a.R+10)^2) := by
  apply (Operands.size a (GapTape.endAt l a.d + 2)).trans
  unfold GapTape.endAt GapTape.diffEnd
  omega

def job : Ports (Fin (width a)) m (last a l) :=
  ⟨v.port.program,pack v.port.num v.port.den v.port.enable v.port.signBit⟩

theorem preserved : Keeps v.P v.port.table := GapTape.finish_keeps _ _ _ _ _ _
theorem keeps : Keeps v.P v.job.tape :=
  v.preserved.trans v.port.preserved (GapTape.ge _ _)

def token (x : Bits m) : Token :=
  form a (v.P.values x ∘ v.row) (v.P.values x ∘ v.col) (v.P.values x v.active)
    (read v.P v.r x) (read v.P v.c x)

theorem numbers (x : Bits m) (hz : v.P.values x v.z = false) (ho : v.P.values x v.one = true) :
    read v.job.tape v.port.num x = (v.token x).numerator ∧
    read v.job.tape v.port.den x = (v.token x).denominator ∧
    v.job.tape.values x v.port.enable = (v.token x).active ∧
    v.job.tape.values x v.port.signBit = (v.token x).negative := by
  let e := GapTape.ge l a.d
  have h := GapTape.finish_correct v.P v.z v.one v.active v.row v.col x hz ho
  obtain ⟨n,d⟩ := v.port.numbers x
  refine ⟨n.trans (congrArg₂ (top a) (v.preserved.read e x _) (v.preserved.read e x _)),
    d.trans (congrArg (bottom a) h.1),?_,?_⟩
  · exact (v.port.preserved.use Port.enough x _).trans (v.preserved.use e x _)
  · exact (v.port.preserved.use Port.enough x _).trans h.2

theorem correct (x : Bits m) (hz : v.P.values x v.z = false) (ho : v.P.values x v.one = true) :
    v.job.bits x = (v.token x).bits a := by
  obtain ⟨hn,hd,he,hs⟩ := v.numbers x hz ho
  change v.job.tape.values x ∘ pack v.port.num v.port.den v.port.enable v.port.signBit = _
  unfold pack
  erw [Rect.join_bits,Rect.join_bits,Rect.join_bits]
  exact congrArg₂ Fin.append
    (congrArg₂ Fin.append
      (congrArg₂ Fin.append (Rect.Bank.digits_eq _ _ x hn) (Rect.Bank.digits_eq _ _ x hd))
      (funext fun _ => he)) (funext fun _ => hs)

def extend {t : ℕ} (le : l ≤ t) (Q : Program m t) : Terms a m t :=
  ⟨Q,lift le v.z,lift le v.one,lift le ∘ v.row,lift le ∘ v.col,lift le v.active,
    lift le ∘ v.r,lift le ∘ v.c⟩

theorem token_extend {t : ℕ} (le : l ≤ t) (Q : Program m t) (keep : Keeps v.P Q) (x : Bits m) :
    (v.extend le Q).token x = v.token x := by
  have e (w : Word (a.d+1) (m+l)) : Q.values x ∘ (lift le ∘ w) = v.P.values x ∘ w :=
    funext fun j => keep.use le x _
  simp only [token,extend,e,keep.read,keep.use]

end Terms
end Fourier.Fmm.Offer
