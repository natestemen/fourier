import Fourier.StaircaseCauchyMoveBuckets

/-!
# Physical input format for the moving run cache

The first bank is exactly the independent cache accepted by the
common-profile compiler. The second contains the area increment
and the signed height events, all encoded modulo the word base.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move

def patch (a : Plan) : Plan := ⟨2*a.K+1,a.d,a.r,Nat.succ_pos _⟩
def bits (a : Plan) := one a + one (patch a)

def phase (a : Plan) (inc : ℕ) (P : Changes a) : Bits (one (patch a)) :=
  let b := patch a
  Fin.append (Digit.binary b.d inc)
    ((fun t : Fin (b.K-1) × Bool × Fin b.d => Digit.binary b.d (number (P t.1) t.2.1) t.2.2) ∘
      (fields b).symm)

def input (a : Plan) (D : YoungDiagram) (A : ListAt a) (inc : ℕ) (P : Changes a) : Bits (bits a) :=
  Fin.append (code a D A) (phase a inc P)

def head (a : Plan) (second : Bool) (j : Fin a.d) : Fin (bits a) :=
  if second then Fin.natAdd (one a) (j.castAdd _) else (j.castAdd _).castAdd _

def access (a : Plan) (j : InputSlot a) (b : Bool) (t : Fin a.d) : Fin (bits a) :=
  match j with
  | .inl i => (Fin.natAdd a.d (fields a (i,b,t))).castAdd (one (patch a))
  | .inr i => Fin.natAdd (one a) (Fin.natAdd a.d (fields (patch a) (i,b,t)))

def scratch (a : Plan) := 2+5*a.d

def ref (a : Plan) (hd : 0 < a.d) := Compact.Sheet.start (head a false ⟨0,hd⟩)

def add (a : Plan) (hd : 0 < a.d) : Arithmetic.Result (bits a) (scratch a) a.d :=
  let p := ref a hd
  ripple false p.tape (p.env.const false) a.d (p.env.source ∘ head a false)
    (p.env.source ∘ head a true)

def z (a : Plan) (hd : 0 < a.d) (b : Bool) :=
  lift (n := bits a) (show (ref a hd).size ≤ scratch a from Nat.le_add_right _ _)
    ((ref a hd).env.const b)

theorem z_read (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) (b : Bool) :
    (add a hd).program.values x (z a hd b) = b :=
  ((ripple_keeps false (ref a hd).tape _ _ _).use (Nat.le_add_right _ _) x _).trans
    ((ref a hd).env.valid x b)

def field (a : Plan) (hd : 0 < a.d) (j : ℕ) (b : Bool) :
    Word a.d (bits a+scratch a) :=
  match select a j with
  | none => fun _ => z a hd false
  | some i => fun t => (access a i b t).castAdd (scratch a)

def raw (a : Plan) (hd : 0 < a.d) : Arithmetic.Frame (bits a) (scratch a) (a.d+a.d) :=
  ⟨(add a hd).program, fun j => Fin.append (field a hd j false) (field a hd j true)⟩

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

theorem access_read (i : InputSlot a) (b : Bool) :
    input a D A inc P ∘ access a i b =
      Digit.binary a.d (number (Sum.elim A P i) b) := by
  funext j
  cases i <;> simp only [Function.comp_apply,input,access,code,phase,one,patch,Fin.append_left,
    Fin.append_right,Equiv.symm_apply_apply,Sum.elim_inl,Sum.elim_inr]
  rename_i k
  have e := (fields (patch a)).symm_apply_apply (k,b,j)
  exact congrArg (fun t : Fin (2*a.K) × Bool × Fin a.d => Digit.binary a.d (number (P t.1) t.2.1) t.2.2) e

theorem field_read (i : Lane a) (b : Bool) :
    (add a hd).program.values (input a D A inc P) ∘ field a hd i b =
      Digit.binary a.d (number (combined A P i) b) := by
  unfold field combined
  cases e : select a i.val with
  | none =>
    funext j
    rw [Function.comp_apply,z_read]
    cases b <;> simp [number,Compact.binary_zero]
  | some t =>
    change _ = Digit.binary a.d (number (Sum.elim A P t) b)
    rw [← access_read (D := D) (inc := inc)]
    exact funext fun _ => Compare.input_value _ _ _

include ha hp small in
theorem num_fit (i : Lane a) (b : Bool) : number (combined A P i) b < 2^a.d := by
  unfold combined
  cases e : select a i.val with
  | none => cases b <;> exact Nat.two_pow_pos _
  | some t =>
    cases t with
    | inl k =>
      cases b
      · exact (ha.small k).1.trans_lt small
      · exact (ha.small k).2.trans_lt small
    | inr k =>
      cases b
      · exact (hp.small k).1
      · exact (hp.small k).2

include small endFit incFit area in
theorem area_read :
    (add a hd).program.values (input a D A inc P) ∘ (add a hd).digits =
      Digit.binary a.d E.card := by
  let p := ref a hd
  let x := input a D A inc P
  have u (b : Bool) : Arithmetic.read p.tape (p.env.source ∘ head a b) x =
      if b then inc else D.card := by
    change Compare.value (p.read x ∘ head a b) = _
    have eq : x ∘ head a b = Digit.binary a.d (if b then inc else D.card) := by
      funext j
      cases b <;> simp only [x,input,head,code,phase,one,patch,Function.comp_apply,Fin.append_left,
        Fin.append_right,Bool.false_eq_true,↓reduceIte]
    rw [show p.read x = x from Compact.Sheet.start_read _ _,eq,
      Digit.binary_value _ _ (by split <;> assumption)]
  have e := ripple_mod p.tape (p.env.const false) (p.env.source ∘ head a false)
    (p.env.source ∘ head a true) x
  rw [u,u,p.env.valid] at e
  apply Digit.value_injective
  rw [Digit.binary_value _ _ endFit]
  exact Nat.ModEq.eq_of_lt_of_lt (e.trans area) (Compare.value_lt _) endFit

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
