import Fourier.StaircaseCauchyEndpointFlags

/-!
# Geometry from the unsigned plateau record alone

The header is a sum of binary changes over the live prefix of the
sorted row array. Each bit telescopes to the appropriate bit of the
row count, including counts zero and K. The layer reads the same
array wires returned as the payload of the finished job.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends
open Compact.Form

variable {α : Type} (bit : ℕ → Bool) (liveAt : ℕ → Compact.Form α)

def changes : ℕ → Compact.Form α
  | 0 => .lit (bit 0)
  | n+1 => plus (changes n) (both (liveAt n) (.lit (bit n ^^ bit (n+1))))

theorem changes_cost (h : ∀ n, (liveAt n).gates = 0) (n : ℕ) :
    (changes bit liveAt n).gates = 2*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [changes,plus,both,gates,gates,gates,h,ih]
    omega

theorem changes_at (x : α → Bool) (k n : ℕ)
    (h : ∀ j < n, (liveAt j).eval x = decide (j < k)) :
    (changes bit liveAt n).eval x = bit (min n k) := by
  induction n with
  | zero => simp [changes]
  | succ n ih =>
    rw [changes,eval_plus,eval_both,eval_lit,h n (by omega),ih (fun j l => h j (by omega))]
    rcases lt_or_ge n k with lt|le
    · rw [decide_eq_true lt,min_eq_left lt.le,min_eq_left (Nat.succ_le_of_lt lt)]
      cases bit n <;> cases bit (n+1) <;> rfl
    · rw [decide_eq_false le.not_gt,min_eq_right le,min_eq_right (by omega)]
      simp

def livePin (a : Plan) (j : ℕ) : Compact.Form (Compact.Fields a) :=
  if h : j < a.K then .pin (false,⟨j,h⟩,Fin.last a.d) else .lit false

def header (a : Plan) (t : Fin a.f) :=
  changes (fun j => Digit.binary a.f j t) (livePin a) a.K

def layer (a : Plan) (o : ℕ) := (pack a o).layer (Equiv.refl _) (header a) a.f

def result (a : Plan) (o : ℕ) : Job (extra a) (Compact.bits a) :=
  let p := pack a o
  let u := layer a o
  ⟨u.size,u.tape,Fin.append u.dest (lift u.ge ∘ p.env.source ∘ (Compact.index a).symm)⟩

theorem result_size (a : Plan) (o : ℕ) :
    (result a o).size ≤ (pack a o).size + a.f*(2*a.K) := by
  refine (layer a o).bill _ ?_
  intro t
  apply le_of_eq
  apply changes_cost
  intro j
  unfold livePin
  split <;> rfl

theorem get_header (a : Plan) (o : ℕ) (x : Bits (extra a)) (t : Fin a.f) :
    (result a o).program.answer (result a o).output x (Compact.header a t) =
      (header a t).eval ((pack a o).read x) := by
  simp only [Program.answer,result,Compact.header,Fin.append_left]
  exact (layer a o).atBit t t.isLt x

theorem get_payload (a : Plan) (o : ℕ) (x : Bits (extra a)) (b : Bool) (j : Fin a.K)
    (i : Fin (a.d+1)) :
    (result a o).program.answer (result a o).output x (Compact.position a b j i) =
      (pack a o).read x (b,j,i) := by
  simp only [Program.answer,result,Compact.position,Fin.append_right,Function.comp_apply,
    Equiv.symm_apply_apply]
  exact (layer a o).kept.use (layer a o).ge x _

end Ends

def geometryJob (a : Plan) (o : ℕ) : Job (extra a) (Compact.bits a) :=
  Ends.result a o

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) {o : ℕ} {T : Table a}
    (offset : w.offset = (o:ℝ)) (fit : Fits R S a.d o) (h : Covers R S T) (v : Bool)

include offset fit h in
theorem geometry_ready :
    (geometryJob a o).program.answer (geometryJob a o).output (profile a v T) =
      Compact.signed c w := by
  unfold geometryJob Compact.signed
  funext i
  change Fin (a.f + 2*(a.K*(a.d+1))) at i
  cases i using Fin.addCases with
  | left t =>
    change (Ends.result a o).program.answer (Ends.result a o).output (profile a v T) (Compact.header a t) =
      Compact.input (Deck.geometry c w) (Compact.header a t)
    rw [Ends.get_header,Compact.header_at,Ends.header,
      Ends.changes_at _ _ _ (Fintype.card (window c).X),min_eq_right w.size]
    · intro j hj
      rw [Ends.livePin,dif_pos hj,Compact.Form.eval_pin,Ends.pack_correct c w offset fit h v,
        Compact.table,if_neg (by decide),Compact.present]
  | right z =>
    obtain ⟨⟨b,j,i⟩,rfl⟩ := (Compact.index a).surjective z
    change (Ends.result a o).program.answer (Ends.result a o).output (profile a v T) (Compact.position a b j i) =
      Compact.input (Deck.geometry c w) (Compact.position a b j i)
    rw [Ends.get_payload,Compact.read,Ends.pack_correct c w offset fit h v]

end Cuts
end Fourier.Staircase.Cauchy
