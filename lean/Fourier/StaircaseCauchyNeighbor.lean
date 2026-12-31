import Fourier.StaircaseCauchyBandLabels

/-!
# Following plateau lengths by exact associative lookup

Every end address except the last is also a unique nonempty start.
The last end has no successor and asks for the padded zero row.
Padding can duplicate a start key but contributes zero to every sum.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends
open Rows (Room endQuery)
variable {R S : YoungDiagram} {a : Plan} {T : Table a}
    (h : Covers R S T)

include h in
theorem follow (i : Room a) (f : ℕ → ℕ → ℕ) (hz : f 0 0 = 0) :
    (∑ j : Room a, if (tile T j).lo = (tile T i).hi then f (tile T j).r (tile T j).s else 0) =
      f (R.rowLen (tile T i).hi) (S.rowLen (tile T i).hi) := by
  rcases (bounded h i).2.1.eq_or_lt with eq|lt
  · rw [eq,(padded R S).1,(padded R S).2,hz]
    apply Finset.sum_eq_zero
    intro j _
    split
    · next l =>
      have := (bounded h j).2.1
      have e : (tile T j).hi = 0 := by
        by_contra! ne
        have := real h j (by omega)
        omega
      rw [full h j e]
      exact hz
    · rfl
  · obtain ⟨j,l,pos⟩ := start_exists h i lt
    have hj : In (tile T j) (tile T i).hi := ⟨l.le,l.symm.trans_lt (real h j pos)⟩
    obtain ⟨r,s⟩ := plateau h j _ hj
    rw [Finset.sum_eq_single j]
    · rw [if_pos l,r,s]
    · intro t _ ne
      split
      · next e =>
        have z : (tile T t).hi = 0 := by
          by_contra! p
          exact ne ((covers h _ lt).unique (show In (tile T t) (tile T i).hi from
            ⟨e.le,e.symm.trans_lt (real h t (by omega))⟩) hj)
        rw [full h t z]
        exact hz
      · rfl
    · simp

def fresh (a : Plan) : Compact.Sheet (extra a) (Fin (extra a)) :=
  Compact.Sheet.start ((0 : Fin 1).castAdd (width a))

def pin (a : Plan) (j : Room a) (b : Fin 4) : Word a.d (extra a + (fresh a).size) :=
  if p : j.val < 2*a.K then
    fun l => (fresh a).env.source (Fin.natAdd 1 (alphabet a (⟨j.val,p⟩,b,l)))
  else fun _ => (fresh a).env.const false

variable (v : Bool) (T)

theorem at_pin (j : Room a) (b : Fin 4) :
    (fresh a).tape.values (profile a v T) ∘ pin a j b =
      Digit.binary a.d (letter (tile T j) b) := by
  funext l
  rw [pin,tile]
  split
  · next p =>
    change (fresh a).read (profile a v T) (Fin.natAdd 1 (alphabet a (⟨j.val,p⟩,b,l))) = _
    simp [fresh,Compact.Sheet.start_read,profile,words]
  · rw [Function.comp_apply,Compact.Form.Env.valid]
    have zero : letter empty b = 0 := by fin_cases b <;> rfl
    rw [zero,Compact.binary_zero]

def neighbor (a : Plan) : Gather.Bank (extra a) (fresh a).size (Shared.height a) a.d (a.d+a.d) where
  tape := (fresh a).tape
  z := (fresh a).env.const false
  one := (fresh a).env.const true
  source j := pin a j 0
  val j := Fin.append (pin a j 2) (pin a j 3)
  request j := pin a j 1

def pair (d x y : ℕ) := Fin.append (Digit.binary d x) (Digit.binary d y)

theorem pair_zero (d : ℕ) : Compare.value (pair d 0 0) = 0 := by
  have e : pair d 0 0 = Digit.binary (d+d) 0 := by
    funext i
    cases i using Fin.addCases <;> simp only [pair,Fin.append_left,Fin.append_right,Compact.binary_zero]
  rw [e,Digit.binary_value _ _ (Nat.two_pow_pos _)]

theorem data (j : Room a) :
    Arithmetic.read (neighbor a).tape ((neighbor a).val j) (profile a v T) =
      Compare.value (pair a.d (tile T j).r (tile T j).s) := by
  apply congrArg Compare.value
  funext i
  cases i using Fin.addCases with
  | left i =>
    simp only [neighbor,Function.comp_apply,Fin.append_left,pair]
    exact congrFun (at_pin T v j 2) i
  | right i =>
    simp only [neighbor,Function.comp_apply,Fin.append_right,pair]
    exact congrFun (at_pin T v j 3) i

variable {T} {o : ℕ} (fit : Fits R S a.d o)

include h fit in
theorem matching (j i : Room a) :
    ((neighbor a).tape.values (profile a v T) ∘ (neighbor a).source j =
      (neighbor a).tape.values (profile a v T) ∘ (neighbor a).request i) ↔
        (tile T j).lo = (tile T i).hi := by
  simp only [neighbor,at_pin]
  change Digit.binary a.d (tile T j).lo = Digit.binary a.d (tile T i).hi ↔ _
  have := bounded h i
  have := bounded h j
  have := fit.1
  have := fit.2
  constructor
  · intro e
    have he := congrArg Compare.value e
    rw [Digit.binary_value _ _ (by omega),Digit.binary_value _ _ (by omega)] at he
    exact he
  · exact congrArg _

include h fit in
theorem after (i : Room a) :
    (neighbor a).result.bits (profile a v T) (Gather.ask i) =
      pair a.d (R.rowLen (tile T i).hi) (S.rowLen (tile T i).hi) := by
  let x := profile a v T
  apply Digit.value_injective
  have eq := (neighbor a).query x ((fresh a).env.valid x false) ((fresh a).env.valid x true) i
  unfold x at eq
  simp only [matching h v fit,data] at eq
  rw [follow h i (fun r s => Compare.value (pair a.d r s)) (pair_zero _),
    Nat.mod_eq_of_lt (Compare.value_lt _)] at eq
  exact eq

end Ends
end Cuts
end Fourier.Staircase.Cauchy
