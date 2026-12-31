import Fourier.StaircaseBisectStream
import Fourier.BooleanOpen

/-!
# A Boolean program with fixed switch addresses

Inputs contain the ordinary binary images of a permutation. The
only extra wires at the start of the computation are two constants,
obtained by xor and negation. A reference to an existing wire costs
no additional instruction.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open Young CliffordT Boolean
open RectangleSchedule.UnitGrid.Chunks.Binary

variable {ι : Type} {r b d C a N m : ℕ} {X : ι → Bits r}

def seed (X : ι → Bits r) (j : Fin r) : File X :=
  ⟨2, (.snoc (.snoc .nil (.xor j j)) (.neg (Fin.last (r+0))))⟩

theorem seed_constants (X : ι → Bits r) (j : Fin r) : (seed X j).Constants := by
  intro v
  cases v with
  | false =>
    refine ⟨(Fin.last (r+0)).castSucc,fun i => ?_⟩
    simp [seed]
    simpa [Op.read] using Program.values_new (n := r) .nil (.xor j j) (X i)
  | true =>
    refine ⟨Fin.last (r+1),fun i => ?_⟩
    simp [seed,Op.read]
    simpa [Op.read] using Program.values_new (n := r) .nil (.xor j j) (X i)

theorem seed_bit (X : ι → Bits r) (j k : Fin r) :
    (seed X j).Has (fun i => X i k) := by
  refine ⟨k.castSucc.castSucc,fun i => ?_⟩
  simp [seed,Program.values_old,Program.values]

theorem binary_bit (v : ℕ) (j : Fin d) : Digit.binary d v j = v.testBit j.val := by
  induction d generalizing v with
  | zero => exact Fin.elim0 j
  | succ d ih =>
    cases j using Fin.cases
    · simp [Digit.binary,Nat.testBit_zero]
    · simp [Digit.binary,Nat.testBit_succ,ih]

def Input (X : ι → Bits r) (g : ι → GroupN b) (d : ℕ) : Prop :=
  ∀ j : Fin b, ∀ k : Fin d, ∃ pos : Fin r,
    ∀ i, X i pos = Digit.binary d (g i j).val k

theorem oneLine_input (hb : b ≤ m) :
    Input (oneLine (d := b) m) id (sizeBits m) := by
  intro j k
  refine ⟨finProdFinEquiv (j.castLE hb,k),fun g => ?_⟩
  simp only [oneLine,field_at,Fin.val_castLE,dif_pos j.isLt,number,id_eq]

theorem Input.read {g : ι → GroupN b} (h : Input X g d) (k : Fin r) (bound : b+1 ≤ 2^d) :
    (seed X k).Perm g := by
  intro j l
  by_cases small : l < d
  · obtain ⟨u,hu⟩ := h j ⟨l,small⟩
    obtain ⟨v,hv⟩ := seed_bit X k u
    exact ⟨v,fun i => (hv i).trans ((hu i).trans (binary_bit _ _))⟩
  obtain ⟨v,hv⟩ := seed_constants X k false
  refine ⟨v,fun i => (hv i).trans (Nat.testBit_lt_two_pow ?_).symm⟩
  exact (g i j).isLt.trans_le (((Nat.le_succ _).trans bound).trans
    (Nat.pow_le_pow_right (by decide) (by omega)))

theorem File.Stream.loaded {P : File X} (l : ι → List Bool) (h : P.Stream l)
    (k : Fin (r+P.size)) :
    ∃ ref, ∀ i, Loaded (P.tape.values (X i)) ref (l i) := by
  obtain ⟨w,hw⟩ := h
  refine ⟨fun j => w[j]?.getD k,fun i j hj => ?_⟩
  rw [← hw i] at hj ⊢
  rw [List.length_map] at hj
  simp [List.getElem?_map,List.getElem?_eq_getElem hj]

structure Source (X : ι → Bits r) (g : ι → GroupN b) (fit : a+b ≤ N) where
  file : File X
  ref : ℕ → Fin (r+file.size)
  loaded : ∀ i, Loaded (file.tape.values (X i)) ref (settings (Benes.actionAt a fit (g i)))

theorem source (lib : Primitives C) {g : ι → GroupN b} (fit : a+b ≤ N)
    (hd : 1 ≤ d) (hb : 1 ≤ b) (bound : b+1 ≤ 2^d) (input : Input X g d) :
    ∃ S : Source X g fit, S.file.size ≤ 2 + 14*C*b*d^5 := by
  obtain ⟨k,_⟩ := input ⟨0,hb⟩ ⟨0,hd⟩
  obtain ⟨Q,hq,tape⟩ := action_stream lib hd fit bound (seed_constants X k)
    (input.read k bound)
  obtain ⟨ref,loaded⟩ := tape.loaded _ (k.castAdd Q.size)
  exact ⟨⟨Q,ref,loaded⟩,hq.le.trans (Nat.add_le_add_left (work_le _ bound) _)⟩

end Fourier.Staircase.Bisection.Controls
