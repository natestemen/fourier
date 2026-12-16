import Fourier.FmmGuardBinding
import Fourier.BatchRatio

/-!
# One-lane probabilities from the actual loader outputs

The comparison is made on the exact payload of each physical lookup.
For a live source it is the integer sparse-tree probability and the
computed flag detects precisely the zero-mass case. A malformed source
is always disabled, regardless of its rectangle keys.
-/

noncomputable section
namespace Fourier.Fmm
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Rect
open Exterior.Batch CliffordT.Boolean.Arithmetic.Cordic

namespace Rect.Command
variable {h d : ℕ}

theorem angle (u : Command d) (D : Dictionary h d) (b : ℕ) (side : Bool) (j : Fin (d+1)) :
    Ratio.angle (u.payload D b side j) = desired u.enabled
      (D.get b side u.slot u.query j.val (u.lower j))
      (D.get b side u.slot u.query (j.val+1) (u.upper j)) := by
  let A := D.get b side u.slot u.query j.val (u.lower j)
  let B := D.get b side u.slot u.query (j.val+1) (u.upper j)
  have l : u.payload D b side j ∘ Ratio.digit false = Digit.binary b A := by
    funext i
    rw [Function.comp_apply,show Ratio.digit false i = (i.castAdd b).castAdd 1 by rfl]
    simp [payload,A]
  have r : u.payload D b side j ∘ Ratio.digit true = Digit.binary b B := by
    funext i
    rw [Function.comp_apply,show Ratio.digit true i = (Fin.natAdd b i).castAdd 1 by
      simp [Ratio.digit,Fin.ext_iff,add_comm]]
    rw [payload,Fin.append_left,Fin.append_right]
  have e : u.payload D b side j (Fin.last (b+b)) = u.enabled := by
    have he : Fin.last (b+b) = Fin.natAdd (b+b) (0 : Fin 1) := Fin.ext rfl
    rw [he]; simp [payload]
  have ha : A < 2^b := D.cap _ _ _ _ _ _
  have hb : B < 2^b := D.cap _ _ _ _ _ _
  rw [Ratio.angle,l,r,e,Digit.binary_value _ _ ha,Digit.binary_value _ _ hb]

end Rect.Command

namespace Lane
variable {a : Plan} {n h g : ℕ} {Z : Type*} [Fintype Z]
  {T : Tree n (a.d+1) Z} {tab : Tree.Table a T}
  {D : Dictionary h a.d} {pos : Z ↪ Fin (2^h)} {mass : Z → ℕ}
  {side : Bool} {x : Bits n} {r : Route n a.d g} {tag : Z → Tag a.d}
  (dict : D.Models T.label mass pos)
  (keys : ∀ z t, key side t (T.label z) = key (!side) t (r.command x).query ↔ tag z = t)
  (terms : ∀ z, tab.value x z =
    if Tag.number (tag z) = (r.command x).slot then mass z else 0)

include dict keys terms in
theorem at_node (s : ℕ) (y : Bits n) (cap : (∑ z ∈ T.node s y, tab.value x z) < 2^a.R) :
    D.get a.R side (r.command x).slot (r.command x).query s (high s (y ∘ T.wire)) =
      ∑ z ∈ T.node s y, tab.value x z := by
  rw [dict.get keys]
  refine Eq.trans (congrArg (· % 2^a.R) ?_) (Nat.mod_eq_of_lt cap)
  rw [Tree.node,Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro z _
  have e : high s (T.label z) = high s (y ∘ T.wire) ↔ T.agrees s y z := high_eq _ _ _
  simp only [terms,e]
  split_ifs <;> grind

include dict keys terms in
theorem root :
    D.root a.R side (r.command x).slot (r.command x).query = tab.total (Fin.last a.d) x := by
  have all : high (a.d+1) (x ∘ T.wire) = fun _ => false :=
    funext fun j => if_neg j.isLt.not_ge
  rw [Dictionary.root,←all]
  exact at_node dict keys terms _ _ (tab.fits (Fin.last a.d) x).2

include dict keys terms in
theorem digit (wire : T.wire = r.partner) (j : Fin (a.d+1)) :
    Ratio.angle ((r.command x).payload D a.R side j) =
      desired (x r.enabled) (tab.first j x) (tab.total j x) := by
  have f : Function.update (r.command x).partner j false =
      Function.update x (T.wire j) false ∘ T.wire := by
    funext u
    by_cases e : u = j
    · subst u; simp
    · rw [Function.update_of_ne e,Function.comp_apply,
        Function.update_of_ne (T.wire.injective.ne e),wire]; rfl
  have s : (r.command x).partner = x ∘ T.wire := by rw [wire]; rfl
  rw [Command.angle,Command.lower,Command.upper,f,s]
  exact congrArg₂ (desired (x r.enabled))
    (at_node dict keys terms j.val _ (tab.fits j x).1)
    (at_node dict keys terms (j.val+1) x (tab.fits j x).2)

end Lane
end Fourier.Fmm
