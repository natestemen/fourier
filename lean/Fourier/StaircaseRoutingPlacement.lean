import Fourier.StaircaseRoutingPrefix
import Fourier.PlacedColumn

/-!
# Running a quantum word on the gathered records

We compare two physical gate lists on every bank input, with fixed values
of the unchanged controls. One list gathers, runs the operation on the
public wires, and reverses the gather. The comparison list places the
operation directly at the corresponding original addresses. In particular,
the updating operation need not permute basis states.
-/

noncomputable section
namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Boolean

variable {n t k m l r q : ℕ}

abbrev ket {q : ℕ} (x : Bits q) := EuclideanSpace.basisFun (Bits q) ℂ x

/-- Expansion on the original ambient register, with spectators unchanged. -/
theorem expand (f : Fin n ↪ Fin q) (w : Circuit n) (x : Bits q) :
    eval (place f w) (ket x) =
      ∑ z : Bits n, eval w (ket (x ∘ f)) z • ket (fill f x z) := by
  ext y
  rw [WithLp.ofLp_sum,Finset.sum_apply]
  by_cases hs : SameOutside f x y
  · have hy : fill f x (y ∘ f) = y := by
      funext j
      by_cases hj : ∃ i, f i = j
      · obtain ⟨i,rfl⟩ := hj; rw [fill_apply]; rfl
      · rw [fill_outside _ _ _ _ hj,hs _ hj]
    rw [eval_place,slice_basis f hs,Fintype.sum_eq_single (y ∘ f)]
    · simp [ket,hy,EuclideanSpace.basisFun_apply]
    · intro z hz
      have ne : y ≠ fill f x z := by
        intro h; apply hz; rw [h]; funext i; simp
      simp [ket,EuclideanSpace.basisFun_apply,ne]
  · unfold SameOutside at hs
    push Not at hs
    obtain ⟨j,hj,hne⟩ := hs
    have out : ¬∃ i, f i = j := by simpa using hj
    rw [column_outside f w x y j out hne]
    symm
    apply Finset.sum_eq_zero
    intro z _
    have ne : y ≠ fill f x z := by
      intro h; apply hne; rw [h,fill_outside _ _ _ _ out]
    simp [ket,EuclideanSpace.basisFun_apply,ne]

/-- Place a word on any ordered list of distinct records. -/
def wires (t r : ℕ) (a : Fin l ↪ Fin m) : Fin (l*r) ↪ Fin (t+m*r) where
  toFun i := let j := finProdFinEquiv.symm i; port t (a j.1) j.2
  inj' := by
    intro i j hij
    obtain ⟨⟨i,b⟩,rfl⟩ := finProdFinEquiv.surjective i
    obtain ⟨⟨j,c⟩,rfl⟩ := finProdFinEquiv.surjective j
    simp only [Equiv.symm_apply_apply,port_inj,a.injective.eq_iff] at hij
    rw [hij.1,hij.2]

@[simp] theorem wires_at (a : Fin l ↪ Fin m) (i : Fin l) (j : Fin r) :
    wires t r a (finProdFinEquiv (i,j)) = port t (a i) j := by
  simp only [wires,Function.Embedding.coeFn_mk,Equiv.symm_apply_apply]

def write (a : Fin l ↪ Fin m) (y : ℕ → Bits r) (z : Bits (l*r)) : ℕ → Bits r :=
  Function.extend (fun i => (a i).val) (fun i j => z (finProdFinEquiv (i,j))) y

theorem write_at (a : Fin l ↪ Fin m) (y : ℕ → Bits r) (z : Bits (l*r)) (i : Fin l) :
    write a y z (a i).val = fun j => z (finProdFinEquiv (i,j)) :=
  (Fin.val_injective.comp a.injective).extend_apply _ y i

theorem write_away (a : Fin l ↪ Fin m) (y : ℕ → Bits r) (z : Bits (l*r)) (i : ℕ)
    (hi : ¬∃ j, (a j).val = i) : write a y z i = y i :=
  Function.extend_apply' _ _ _ hi

theorem write_move (a b : Fin l ↪ Fin m) (π : Equiv.Perm ℕ)
    (agree : ∀ i, π (b i).val = (a i).val) (y : ℕ → Bits r) (z : Bits (l*r)) :
    write a y z ∘ π = write b (y ∘ π) z := by
  funext i
  by_cases hi : ∃ j, (b j).val = i
  · obtain ⟨j,rfl⟩ := hi
    rw [Function.comp_apply,agree,write_at,write_at]
  · have ho : ¬∃ j, (a j).val = π i := by
      rintro ⟨j,h⟩
      exact hi ⟨j,π.injective ((agree j).trans h)⟩
    rw [Function.comp_apply,write_away _ _ _ _ ho,write_away _ _ _ _ hi]; rfl

def image (m k : ℕ) (x : Bits n) (y : ℕ → Bits r) := layout k x (pack m y)

theorem payload (x : Bits n) (y : ℕ → Bits r) (i : Fin m) (j : Fin r) :
    image m k x y (port (n+k) i j) = y i.val j := by
  rw [image,port]
  refine (layout_output x (pack m y) (finProdFinEquiv (i,j))).trans ?_
  simp [pack]

theorem image_write (a : Fin l ↪ Fin m) (x : Bits n) (y : ℕ → Bits r) (z : Bits (l*r)) :
    fill (wires (n+k) r a) (image m k x y) z = image m k x (write a y z) := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    have out : ¬∃ i, wires (n+k) r a i = j.castAdd (m*r) := by
      rintro ⟨i,hi⟩
      obtain ⟨⟨i,b⟩,rfl⟩ := finProdFinEquiv.surjective i
      rw [wires_at] at hi
      exact port_separate _ _ _ hi.symm
    rw [fill_outside _ _ _ _ out]
    exact layout_below _ _ _ _ j.isLt
  | right j =>
    obtain ⟨⟨i,b⟩,rfl⟩ := finProdFinEquiv.surjective j
    change fill _ _ z (port (n+k) i b) = image _ _ _ _ (port (n+k) i b)
    rw [payload]
    by_cases hi : ∃ u, (a u).val = i.val
    · obtain ⟨u,hu⟩ := hi
      rw [← Fin.ext hu,←wires_at,fill_apply,write_at]
    · have out : ¬∃ j, wires (n+k) r a j = port (n+k) i b := by
        rintro ⟨j,hj⟩
        obtain ⟨⟨u,d⟩,rfl⟩ := finProdFinEquiv.surjective j
        rw [wires_at] at hj
        exact hi ⟨u,congrArg Fin.val (port_inj.mp hj).1⟩
      rw [fill_outside _ _ _ _ out,payload,write_away _ _ _ _ hi]

/-- A clean permutation of the bank, with the control and workspace
registers fixed. -/
def Moves (m k : ℕ) (x : Bits n) (π : Equiv.Perm ℕ) (g : Circuit (n+k+m*r)) : Prop :=
  ∀ y : ℕ → Bits r, eval g (ket (image m k x y)) = ket (image m k x (y ∘ π))

theorem Moves.conjugate {π : Equiv.Perm ℕ} {x : Bits n} {g : Circuit (n+k+m*r)}
    (h : Moves (r := r) m k x π g) (a b : Fin l ↪ Fin m)
    (agree : ∀ i, π (b i).val = (a i).val) (w : Circuit (l*r)) (y : ℕ → Bits r) :
    eval (g ++ place (wires (n+k) r b) w ++ CliffordT.reverse g) (ket (image m k x y)) =
      eval (place (wires (n+k) r a) w) (ket (image m k x y)) := by
  have eq : image m k x y ∘ wires (n+k) r a =
      image m k x (y ∘ π) ∘ wires (n+k) r b := by
    funext j
    obtain ⟨⟨i,d⟩,rfl⟩ := finProdFinEquiv.surjective j
    simp [payload,agree]
  rw [eval_append,eval_append,h,eval_reverse]
  apply (eval g).symm_apply_eq.mpr
  rw [expand,expand,eq,map_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  erw [map_smul,image_write,image_write,h (write a y z),write_move a b π agree]

def front (cap : l ≤ m) : Fin l ↪ Fin m := ⟨Fin.castLE cap,fun _ _ h => Fin.castLE_inj.mp h⟩

namespace Join
open Boolean.Arithmetic
variable {h d b : ℕ} (B : Gather.Bank n k h d b)

theorem moves (x : Bits n) (r : ℕ) :
    Moves (r := r) (2^h) (scratch h d b k) x (route B x) (move B r) := forward B x

/-- The physically emitted circuit depends on the public size of the
operand bank. The original names may be in superposition. -/
def runLeaf (cap : l ≤ 2^h) (r : ℕ) (w : Circuit (l*r)) :=
  move B r ++ place (wires (n+scratch h d b k) r (front cap)) w ++
    CliffordT.reverse (move B r)

theorem runLeaf_gates (cap : l ≤ 2^h) (r : ℕ) (w : Circuit (l*r)) :
    (runLeaf B cap r w).length ≤
      w.length + 2 * (30*k + 1900*2^h*(h+1)^2*(d+b+r+1)) := by
  rw [runLeaf,List.length_append,List.length_append,place_length,reverse_length]
  have := gates B r
  omega

theorem runLeaf_correct {x : Bits n} {slot : Fin l ↪ Fin (2^h)}
    (addr : Fin l ↪ Fin (2^h)) {weight : Fin l → ℕ}
    (a : Requests B x slot addr weight) (dec : StrictAnti weight) (cap : l ≤ 2^h)
    (w : Circuit (l*r)) (y : ℕ → Bits r) :
    eval (runLeaf B cap r w) (ket (image (2^h) (scratch h d b k) x y)) =
      eval (place (wires (n+scratch h d b k) r addr) w)
        (ket (image (2^h) (scratch h d b k) x y)) := by
  apply (moves B x r).conjugate
  intro i
  have hi : (route B x).symm (addr i).val = i.val := a.prescribed addr.injective dec i
  exact (congrArg (route B x) hi).symm.trans ((route B x).apply_symm_apply _)

end Join

end Fourier.Staircase.Routing
