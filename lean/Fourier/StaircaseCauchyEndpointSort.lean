import Fourier.StaircaseCauchyEndpointBits

/-!
# Fixed-comparator sorting of both candidate arrays

Only the chosen band moves during a pass. Old wires and constants
are kept for the second pass. Both public networks operate at the
same power-of-two padded capacity.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Ends.Sort
open Rows (Room)
abbrev Page (a : Plan) := Compact.Sheet (extra a) (Fields a)

variable {a : Plan} (p : Page a) (b : Bool)

def src : Arithmetic.Frame (extra a) p.size (a.d+1) :=
  ⟨p.tape,fun j i => if h : j < 2^Shared.height a then p.env.source (b,⟨j,h⟩,i)
    else p.env.const false⟩

def cost (a : Plan) (k : ℕ) :=
  Arithmetic.Frame.forwardEnd (a.d+1) (a.d+1) (Comparator.sort (Shared.height a) id) k

def pass : Arithmetic.Frame (extra a) (cost a p.size) (a.d+1) :=
  Arithmetic.Frame.forward id (Comparator.sort (Shared.height a) id) (src p b) (p.env.const false)

theorem keep : Keeps p.tape (pass p b).tape := Arithmetic.Frame.forward_keeps
  id (Comparator.sort (Shared.height a) id) (src p b) _

theorem ge (a : Plan) (k : ℕ) : k ≤ cost a k := Arithmetic.Frame.forward_ge _ _ _ _

def applyTo : Page a :=
  let f := pass p b
  let e := p.env.move f.tape (ge a p.size) (keep p b)
  ⟨_,f.tape,{e with source := fun t => if t.1 = b then f.reg t.2.1 t.2.2 else e.source t}⟩

theorem price : (applyTo p b).size ≤
    p.size + 2^Shared.height a * Shared.height a ^ 2 * (5*(a.d+1)+6*(a.d+1)) :=
  Arithmetic.Frame.forward_gates _ _ _ _

def view (x : Bits (extra a)) (i : Room a) : Bits (a.d+1) :=
  fun j => p.read x (b,i,j)

variable (x : Bits (extra a))

theorem initial (i : Room a) : (src p b).bits x i = view p b x i := by
  funext j
  simp only [src,Arithmetic.Frame.bits,Function.comp_apply,dif_pos i.isLt,Fin.eta]
  rfl

theorem here (i : Room a) : view (applyTo p b) b x i = (pass p b).bits x i := by
  funext j
  change (pass p b).tape.values x (if b = b then _ else _) = _
  rw [if_pos rfl]
  rfl

theorem there (t : Bool) (ne : t ≠ b) : view (applyTo p b) t x = view p t x := by
  funext i j
  change (pass p b).tape.values x (if t = b then _ else _) = _
  rw [if_neg ne]
  exact (keep p b).use (ge a p.size) x (p.env.source (t,i,j))

def key (a : Plan) := @Arithmetic.Frame.key (a.d+1) (a.d+1) id

theorem routed : (pass p b).bits x = Comparator.run (key a)
    (Comparator.sort (Shared.height a) id) ((src p b).bits x) :=
  Arithmetic.Frame.forward_action _ _ _ _ _ (p.env.valid _ _)

theorem permuted : ∃ π : Equiv.Perm (Room a), view (applyTo p b) b x = view p b x ∘ π := by
  let π := Comparator.finiteRoute (key a) ((src p b).bits x)
    (Comparator.sort_support (Shared.height a) id)
  refine ⟨π,?_⟩
  funext i
  rw [here,routed,Comparator.routed,Function.comp_apply,← initial]
  rfl

theorem ordered : Monotone (Compare.value ∘ view (applyTo p b) b x) := by
  intro i j h
  rcases h.eq_or_lt with e|lt
  · rw [e]
  have ord : Comparator.Ordered (key a) id ((pass p b).bits x) (2^Shared.height a) := by
    rw [routed]
    exact Comparator.sort_sorted _ _ Function.injective_id _
  have e := ord i j lt j.isLt
  simp only [Function.comp_apply,here]
  simp only [id_eq,key,Arithmetic.Frame.key,Function.comp_id,Int.ofNat_le] at e
  exact e

def both (a : Plan) (o : ℕ) : Page a := applyTo (applyTo (raw a o) false) true

theorem both_order (a : Plan) (o : ℕ) (b : Bool) (x : Bits (extra a)) :
    Monotone (Compare.value ∘ view (both a o) b x) := by
  unfold both
  cases b
  · rw [there _ _ _ _ (by decide)]
    exact ordered _ _ _
  · exact ordered _ _ _

theorem both_perm (a : Plan) (o : ℕ) (b : Bool) (x : Bits (extra a)) :
    ∃ π : Equiv.Perm (Room a), view (both a o) b x = view (raw a o) b x ∘ π := by
  unfold both
  cases b
  · rw [there _ _ _ _ (by decide)]
    exact permuted _ _ _
  · obtain ⟨π,e⟩ := permuted (applyTo (raw a o) false) true x
    rw [there (raw a o) false x true (by decide)] at e
    exact ⟨π,e⟩

theorem sorted_hits {I : Type} [LinearOrder I] {r : I → ℕ}
    {R S : YoungDiagram} {T : Table a} (h : Covers R S T) {o : ℕ}
    (fit : Fits R S a.d o) (v : Bool) (b : Bool)
    (good : Band.Hits r (array R S T o b)) :
    Band.Hits r (view (both a o) b (profile a v T)) := by
  obtain ⟨π,e⟩ := both_perm a o b (profile a v T)
  have eq : view (raw a o) b (profile a v T) = array R S T o b :=
    funext fun i => funext fun j => row_bits h fit v b i j
  rw [e,eq]
  exact good.permute π

end Ends.Sort
end Cuts
end Fourier.Staircase.Cauchy
