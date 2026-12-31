import Fourier.StaircaseCauchyMoveValid

/-!
# Reading a fresh run cache onto an XOR target

The area adder's wires are retained through the two sorts. The
low-rank records of the reversed second sort give the exact target
cache, in the same format as the old input.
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

def last (a : Plan) (hd : 0 < a.d) := Arithmetic.Frame.forwardEnd (a.d+a.d) a.d
  (Comparator.sort (depth a) id) (stage a hd).size

theorem hold (a : Plan) (hd : 0 < a.d) :
    Keeps (stage a hd).tape (finish a hd).tape :=
  Arithmetic.Frame.forward_keeps (keyField a) _ (frame a hd) _

theorem le (a : Plan) (hd : 0 < a.d) : (stage a hd).size ≤ last a hd :=
  Arithmetic.Frame.forward_ge _ _ _ _

def areaWord (a : Plan) (hd : 0 < a.d) : Word a.d (bits a+last a hd) :=
  lift (le a hd) ∘ lift (stage_ge a hd) ∘ lift (scan_le a) ∘ lift (ge a) ∘ (add a hd).digits

def location (a : Plan) (hd : 0 < a.d) (i : Fin (a.K-1)) (b : Bool) :
    Word a.d (bits a+last a hd) :=
  (finish a hd).reg (Fin.rev (i.castLE (room a))) ∘ if b then payField a else keyField a

def job (a : Plan) (hd : 0 < a.d) : Job (bits a) (one a) :=
  ⟨_,(finish a hd).tape,Fin.append (areaWord a hd)
    ((fun t : Fin (a.K-1) × Bool × Fin a.d => location a hd t.1 t.2.1 t.2.2) ∘
      (fields a).symm)⟩

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include small endFit incFit area in
theorem header_ok :
    (finish a hd).tape.values (input a D A inc P) ∘ areaWord a hd =
      Digit.binary a.d E.card := by
  rw [← area_read (A := A) (P := P) hd small endFit incFit area]
  funext i
  have e := (keeps a hd).trans ((retain a hd).trans
    ((stage_kept a hd).trans (hold a hd) (stage_ge a hd)) (scan_le a)) (ge a)
  exact e _ ((add a hd).digits i) (areaWord a hd i) rfl

include ha hp small endFit in
theorem stored (i : Fin (a.K-1)) (b : Bool) :
    (finish a hd).tape.values (input a D A inc P) ∘ location a hd i b =
      Digit.binary a.d (number (result a hd D E A inc P i) b) := by
  apply Digit.value_injective
  have eq : Compare.value ((finish a hd).tape.values (input a D A inc P) ∘ location a hd i b) =
      number (result a hd D E A inc P i) b :=
    emitted hd ha hp small endFit (i.castLE (room a)) b
  rw [Digit.binary_value _ _ (by rw [← eq]; exact Compare.value_lt _)]
  exact eq

include ha hp small endFit incFit area in
theorem exact_output :
    (job a hd).program.answer (job a hd).output (input a D A inc P) =
      code a E (result a hd D E A inc P) := by
  funext j
  change Fin (a.d+(a.K-1)*(2*a.d)) at j
  cases j using Fin.addCases with
  | left i =>
    simp only [Program.answer,job,code,Fin.append_left]
    exact congrFun (header_ok (A := A) (P := P) hd small endFit incFit area) i
  | right j =>
    obtain ⟨⟨i,b,t⟩,rfl⟩ := (fields a).surjective j
    simp only [Program.answer,job,code,Fin.append_right,Function.comp_apply,
      Equiv.symm_apply_apply]
    exact congrFun (stored (inc := inc) hd ha hp small endFit i b) t

include ha hp small endFit incFit area in
theorem ready (cap : Nat.sqrt (2*E.card) ≤ a.K-1) :
    ∃ B : ListAt a, Normal E B ∧ Describes a E B ∧
      (job a hd).program.answer (job a hd).output (input a D A inc P) = code a E B := by
  have eq := result_ok (inc := inc) hd ha hp small endFit cap
  exact ⟨_,eq,eq.describes (a := a) rfl,exact_output hd ha hp small endFit incFit area⟩

include ha hp small endFit incFit area in
theorem update {B : ListAt a} (cap : Nat.sqrt (2*E.card) ≤ a.K-1) (hB : Normal E B) :
    (job a hd).program.answer (job a hd).output (input a D A inc P) = code a E B := by
  rw [exact_output hd ha hp small endFit incFit area]
  exact congrArg (code a E) ((result_ok hd ha hp small endFit cap).unique hB)

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
