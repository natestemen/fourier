import Fourier.StaircaseStripSigns
import Fourier.StaircaseCauchyToggle

/-!
# Updating a field while recycling the difference register

The forward and return programs may differ. Only their answers on the
two states connected by a transition must agree. Both answers are the
bitwise difference of the two fields. No extension off the promise is
assumed involutive.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Mutation
open CliffordT CliffordT.Boolean CliffordT.Reversible Cauchy

variable {n c w u : ℕ} (e : Fin w ↪ Fin n)

def dst (c : ℕ) : Fin w ↪ Fin (n+c+w) where
  toFun i := (e i).castLE (by omega)
  inj' _ _ h := e.injective (Fin.castLE_injective _ h)

theorem split (c : ℕ) (i j : Fin w) : Fin.natAdd (n+c) i ≠ dst e c j := by
  simp only [ne_eq,Fin.ext_iff,Fin.val_natAdd,dst,Function.Embedding.coeFn_mk,Fin.val_castLE]
  omega

def flip (c : ℕ) : Circuit (n+c+w) :=
  lower (toggles (dst e c) (Fin.natAdd (n+c)) (split e c) (List.finRange w))

theorem price (c : ℕ) : (flip e c).length = w := by
  rw [flip,toggles_cost,List.length_finRange]

variable (x y : Bits n) (v : Bits w)
    (outside : SameOutside e x y) (diff : ∀ i, (x (e i) ^^ v i) = y (e i))

include outside diff in
theorem change_bits (c : ℕ) :
    execute (toggles (dst e c) (Fin.natAdd (n+c)) (split e c) (List.finRange w))
      (layout c x v) = layout c y v := by
  funext j
  by_cases h : ∃ i, dst e c i = j
  · obtain ⟨i,rfl⟩ := h
    rw [touched _ _ _ _ (List.nodup_finRange _) _ i (List.mem_finRange i)]
    have f (z : Bits n) : layout c z v (dst e c i) = z (e i) := layout_input z v (e i)
    rw [f,f]
    exact (congrArg (x (e i) ^^ ·) (layout_output x v i)).trans (diff i)
  · rw [untouched _ _ _ _ _ _ (fun i _ h' => h ⟨i,h'.symm⟩)]
    by_cases z : j.val < n
    · rw [layout,dif_pos z,layout,dif_pos z]
      exact outside _ fun ⟨i,hi⟩ => h ⟨i,Fin.ext (congrArg (Fin.val (n := n)) hi)⟩
    · simp only [layout,dif_neg z]

def ket (c : ℕ) (x : Bits n) (v : Bits w) := EuclideanSpace.basisFun _ ℂ (layout c x v)
def blank (w : ℕ) : Bits w := fun _ => false

variable (f g : Circuit (n+c+w)) (room : n+c+w ≤ n+u+1)

def circuit : Circuit (n+u+1) :=
  place (Source.wires room) (f ++ flip e c ++ reverse g)

theorem count : (circuit e f g room).length = f.length + w + g.length := by
  rw [circuit,place_length,List.length_append,List.length_append,price,reverse_length]

private theorem open_ket (room : n+c+w ≤ n+u+1) (x : Bits n) :
    Digit.ket u x false = Source.embed room (ket c x (blank w)) := by
  have fit : n ≤ n+u+1 := by omega
  rw [Sign.padded x fit,ket,Source.embed_basis]
  have eq : Source.pad room (layout c x (blank w)) = Source.pad fit x := by
    funext i
    by_cases e : i.val < n+c+w
    · simp [Source.pad,e,layout,blank]
    · simp [Source.pad,e,show ¬i.val < n by omega]
  rw [eq]

include outside diff in
theorem apply (init : eval f (ket c x (blank w)) = ket c x v)
    (clear : eval g (ket c y (blank w)) = ket c y v) :
    eval (circuit e f g room) (Digit.ket u x false) = Digit.ket u y false := by
  have turn : eval (flip e c) (ket c x v) = ket c y v := by
    rw [flip,ket,eval_lower_basis,change_bits e x y v outside diff]
    rfl
  rw [open_ket room,open_ket room,circuit,Source.run,eval_append,eval_append,
    init,turn,← clear,eval_reverse,LinearIsometryEquiv.symm_apply_apply]

end Fourier.Staircase.Peel.Mutation
