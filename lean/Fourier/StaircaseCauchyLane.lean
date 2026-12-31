import Fourier.StaircaseCauchyGuard
import Fourier.StaircaseCauchyExchange
import Fourier.SeedHadamard

/-!
# Exact local gates on the same lane map as the catalog

The phase and descriptor operations below do not require clean input
lanes. The proof uses the read and flip laws to identify all untouched
physical bits, including retained data.
-/

noncomputable section
open scoped Classical Matrix InnerProduct
namespace Fourier.Staircase.Cauchy.Local
open CliffordT Exterior Exterior.Batch Fmm.Rect
variable {n m k q : ℕ} {T : Type} (G : Circuit n)

def matrix : Particle.Op (Bits n) := Matrix.of fun y x => eval G (ket x) y

theorem matrix_basis (x : Bits n) :
    (matrix G).toEuclideanLin (ket x) = eval G (ket x) := by
  ext y
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,ket,EuclideanSpace.basisFun_apply,matrix]

theorem matrix_iso : (matrix G)ᴴ * matrix G = 1 := by
  ext i j
  have e := (eval G).inner_map_map (ket i) (ket j)
  rw [PiLp.inner_apply] at e
  simp only [RCLike.inner_apply] at e
  rw [Matrix.mul_apply]
  refine Eq.trans (b := ∑ v, (eval G (ket j)) v * star ((eval G (ket i)) v)) ?_ ?_
  · exact Finset.sum_congr rfl (fun _ _ => mul_comm _ _)
  · erw [e]
    simp [ket,EuclideanSpace.basisFun_apply,EuclideanSpace.inner_single_left,
      PiLp.single_apply,Matrix.one_apply]

variable (E : LaneMap T n m k) (fit : m ≤ q)

def lane (i : Fin k) : Fin n ↪ Fin q :=
  (show Fin n ↪ Fin m from ⟨fun j => E.slot (i,j),
    fun _ _ h => (Prod.mk.inj (E.slot.injective h)).2⟩).trans (Source.wires fit)

def output := Particle.tapeCode fit E.encode

theorem read (i : Fin k) (z : Fin k → Bits n) (t : T) :
    output E fit (t,z) ∘ lane E fit i = z i :=
  funext fun j => (Source.pad_wire fit _ _).trans (E.read t z i j)

theorem outside (i : Fin k) (z : Fin k → Bits n) (t : T) (y : Bits n) :
    SameOutside (lane E fit i) (output E fit (t,z))
      (output E fit (t,Function.update z i y)) := by
  intro j outside
  change Source.pad fit (E.encode (t,z)) j = Source.pad fit (E.encode (t,_)) j
  by_cases eq : j.val < m
  · let p : Fin m := ⟨j,eq⟩
    rw [show j = Source.wires fit p from Fin.ext rfl,Source.pad_wire,Source.pad_wire]
    by_cases e : ∃ v, E.slot v = p
    · obtain ⟨⟨a,b⟩,hb⟩ := e
      have ne : a ≠ i := fun e => outside ⟨b,by
        subst a
        exact congrArg (Source.wires fit) hb⟩
      rw [← hb,E.read,E.read,Function.update_of_ne ne]
    · exact spectator E _ _ _ _ (fun i h => e ⟨i,h.symm⟩)
  · rw [Source.pad_outside _ _ _ (le_of_not_gt eq),Source.pad_outside _ _ _ (le_of_not_gt eq)]

def piece (i : Fin k) := place (lane E fit i) G

theorem column (t : T) (z : Fin k → Bits n) (i : Fin k) :
    eval (piece G E fit i) (ket (output E fit (t,z))) =
      ∑ y, matrix G y (z i) • ket (output E fit (t,Function.update z i y)) := by
  ext x
  rw [WithLp.ofLp_sum,Finset.sum_apply]
  by_cases h : SameOutside (lane E fit i) (output E fit (t,z)) x
  · have e (y : Bits n) : x = output E fit (t,Function.update z i y) ↔ x ∘ lane E fit i = y := by
      have a : SameOutside (lane E fit i) x (output E fit (t,Function.update z i y)) :=
        fun j hj => (h j hj).symm.trans (outside E fit i z t y j hj)
      rw [a.eq_iff _,read,Function.update_self]
    rw [piece,eval_place,ket,slice_basis _ h,read,Finset.sum_eq_single (x ∘ lane E fit i)]
    · rw [PiLp.smul_apply,ket,EuclideanSpace.basisFun_apply,EuclideanSpace.basisFun_apply,PiLp.single_apply,
        if_pos ((e _).mpr rfl),smul_eq_mul,mul_one]
      simp [matrix,ket,EuclideanSpace.basisFun_apply]
    · intro y _ neq
      rw [PiLp.smul_apply,ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,
        if_neg (mt (e _).mp (Ne.symm neq)),smul_zero]
    · simp
  · unfold SameOutside at h
    push Not at h
    obtain ⟨j,hj,ne⟩ := h
    have e : ¬∃ b, lane E fit i b = j := by simpa using hj
    rw [piece,ket,column_outside _ _ _ _ _ e ne]
    symm
    refine Finset.sum_eq_zero (fun y _ => ?_)
    have no : x ≠ output E fit (t,Function.update z i y) :=
      fun a => ne ((outside E fit i z t y j e).trans (congrFun a j).symm)
    rw [PiLp.smul_apply,ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,if_neg no,smul_zero]

def word := Digit.flatten (piece G E fit) (List.finRange k).reverse

theorem price : (word G E fit).length ≤ k*G.length := by
  simpa only [List.length_reverse,List.length_finRange] using
    flatten_price (piece G E fit) (P := G.length) (fun i => (place_length _ _).le)
      (List.finRange k).reverse

theorem product (l : List (Fin k)) :
    eval (Digit.flatten (piece G E fit) l) =
      Digit.product (fun i => eval (piece G E fit i)) l := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    ext x
    rw [Digit.flatten,eval_append,ih,Digit.product]; rfl

variable [Fintype T]

theorem runs :
    Runs (Particle.common E fit) (Particle.common E fit) (word G E fit) (matrix G) 0 := by
  intro z
  rw [zero_mul,dist_le_zero,word,product]
  exact all_lanes (matrix G) _ (column G E fit) z

end Fourier.Staircase.Cauchy.Local
