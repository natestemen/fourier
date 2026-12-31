import Fourier.StaircaseCauchyAmplify

/-!
# The occupied lanes of the antisymmetrizer as a mutable bank

The whole secondary bank is reused, including arbitrary superpositions
of sorted seeds and all scratch. The flip identity below holds even on
noncanonical word values.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (data guarded)
open CliffordT.Antisym CliffordT.Boolean Arithmetic

namespace Carrier
variable (a : Plan)
abbrev Cells (a : Plan) := Fin (2^a.height) → Bits (Antisym.bits a)

def word (z : Cells a) : Labels a.height (Antisym.bits a) :=
  fun i => ⟨Compare.value (z i),Compare.value_lt (z i)⟩

theorem recover (z : Cells a) (i : Fin (2^a.height)) :
    Digit.binary (Antisym.bits a) (word a z i).val = z i :=
  Digit.value_injective (Digit.binary_value _ _ (word a z i).isLt)

def encode : Particle.Seeds a × Cells a ↪ Bits (data a) where
  toFun p := second (word a p.2) (Exterior.word p.1)
  inj' := by
    rintro ⟨s,x⟩ ⟨t,y⟩ h
    obtain ⟨e,f⟩ := second_inj h
    refine Prod.ext (words_inj f) ?_
    change x = y
    funext i
    rw [← recover a x i,← recover a y i]
    exact congrArg (fun v => Digit.binary (Antisym.bits a) (v i).val) e

def slots : Fin (2^a.height) × Fin (Antisym.bits a) ↪ Fin (data a) where
  toFun p := Particle.Tagged.wire a p.1 p.2
  inj' := by
    rintro ⟨i,j⟩ ⟨r,s⟩ h
    have e : position i j = position r s := Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))
    rw [← at_position,← at_position] at e
    exact finProdFinEquiv.injective ((Antisym.slot _ _).injective e)

theorem read (s : Particle.Seeds a) (z : Cells a) (i : Fin (2^a.height))
    (j : Fin (Antisym.bits a)) :
    encode a (s,z) (slots a (i,j)) = z i j :=
  (Particle.Tagged.read_wire a (word a z) (Exterior.word s) i j).trans (congrFun (recover a z i) j)

theorem outside (s : Particle.Seeds a) (x y : Cells a) (v : Fin (data a))
    (off : ¬ ∃ p, slots a p = v) :
    encode a (s,x) v = encode a (s,y) v := by
  let b := Transfer.width a.height (Antisym.bits a) + Transfer.scratch a.height (Antisym.bits a)
  by_cases lo : v.val < b
  · exact layout_below _ _ _ _ lo
  let u : Fin (Transfer.width a.height (Antisym.bits a)) :=
    ⟨v.val-b,by
      have : v.val < b+Transfer.width a.height (Antisym.bits a) := v.isLt
      omega⟩
  have eq : v = u.natAdd b := Fin.ext (by simp [u]; omega)
  have empty : ¬∃ p, Antisym.slot a.height (Antisym.bits a) p = u := by
    rintro ⟨p,hp⟩
    obtain ⟨⟨i,j⟩,rfl⟩ := finProdFinEquiv.surjective p
    rw [at_position] at hp
    exact off ⟨(i,j),(congrArg (Fin.natAdd b) hp).trans eq.symm⟩
  rw [eq]
  exact (layout_output _ _ u).trans
    ((same_packed (word a x) (word a y) (Exterior.word s) u empty).trans
      (layout_output _ _ u).symm)

def lanes : LaneMap (Particle.Seeds a) (Antisym.bits a) (data a) (2^a.height) where
  encode := encode a
  slot := slots a
  read := read a
  flipAt s z i j := by
    funext v
    by_cases e : ∃ p, slots a p = v
    · obtain ⟨⟨r,t⟩,rfl⟩ := e
      rw [read,CliffordT.flip,read]
      by_cases eq : r = i
      · subst r
        simp [CliffordT.flip,(slots a).injective.eq_iff]
      · simp [eq,(slots a).injective.eq_iff]
    · rw [flip_other (show v ≠ slots a (i,j) from fun h => e ⟨_,h.symm⟩)]
      exact outside a _ _ _ _ e

theorem aligned {t : ℕ} (cap : t ≤ a.K) (s : Particle.Seeds a)
    (x : Fin (2^a.height) → Particle.Tagged.Both a t) :
    (lanes a).encode (s,Address.raw a cap ∘ x) = Particle.Tagged.bank a cap (s,x) := by
  have e : word a (Address.raw a cap ∘ x) = Particle.Tagged.label a cap ∘ x :=
    funext fun i => Fin.ext (Digit.binary_value _ _ (Particle.Tagged.number_lt a cap (x i)))
  exact congrArg (fun z => second z (Exterior.word s)) e

end Carrier
end Fourier.Staircase.Cauchy
