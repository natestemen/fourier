import Fourier.FmmSquarePorts

/-!
# Parallel square calls by a padded star and two ratio filters

The filters need only a column specification on live labels and on
the original exterior dummies, plus unitarity. Their behavior on all
other columns cancels against their inverses. The star acts on the
three dummy bands by the ordinary padding convention.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square.Pulse
open FiniteExterior Exterior Exterior.Batch Exterior.Padding CliffordT

variable {p : Plan} {I T : Type} [Fintype I] [LinearOrder I] [Fintype T]
    {N k q : ℕ} (S : Square p I) (spare : Fintype.card I < p.K)
    (r : ℕ) (cap : Fintype.card I ≤ N)

private abbrev ordered {ι : Type} [DecidableEq ι] (o : LinearOrder ι) : LinearOrder ι :=
  { o with
    toDecidableEq := inferInstance
    compare_eq_compareOfLessAndEq := by
      intro x y
      refine (o.compare_eq_compareOfLessAndEq x y).trans ?_
      unfold compareOfLessAndEq
      congr 2 }

scoped instance poleOrder (I : Type) [Fintype I] [LinearOrder I] : LinearOrder (Option I) :=
  ordered (LinearOrder.lift' (Fintype.equivFin (Option I)) (Fintype.equivFin (Option I)).injective)

abbrev Operator (N : ℕ) (I : Type) := Matrix (Hall N I) (Hall N I) ℂ

def starBlock (N : ℕ) := extend (N+N+N) (S.enlarge spare r).geom.matrix

theorem star_iso : (starBlock S spare r N)ᴴ * starBlock S spare r N = 1 :=
  by
    rw [starBlock,extend,Matrix.conjTranspose_submatrix,Matrix.submatrix_mul_equiv,
      Matrix.fromBlocks_conjTranspose,Matrix.fromBlocks_multiply]
    simp [(S.enlarge spare r).orthogonal.1,Matrix.fromBlocks_one,Matrix.submatrix_one_equiv]

theorem overlap (i j : I) :
    ((pair (main N) (row cap) S.post)ᴴ *
      (starBlock S spare r N * pair (main N) (col cap) S.pre)) i j =
      (1/2:ℂ) * S.geom.matrix i j := by
  rw [pair_row,pair_col,pair_col]
  have gap : starBlock S spare r N (row cap i) (col cap j) = 0 := by
    have h := reject_ne cap i j
    simp only [row,col,ne_eq,Equiv.apply_eq_iff_eq,Sum.inl.injEq] at h
    simp only [starBlock,extend,row,col,Matrix.submatrix_apply,ofLex_toLex,
      Matrix.fromBlocks_apply₁₁,Matrix.one_apply,if_neg h]
  rw [gap]
  have t := congrArg Complex.ofReal (S.filtered spare r i j)
  simpa [starBlock,extend,main,real,row,col,Geometry.matrix] using t

structure Filter (f : I → Hall N I) (a : I → ℝ) (P : Operator N I) : Prop where
  unit : Pᴴ * P = 1
  inert : P * L N I = L N I
  split : P * E N I = pair (main N) f a

variable {P Q : Operator N I}
    (hP : Filter (col cap) S.pre P) (hQ : Filter (row cap) S.post Q)

def body (P Q : Operator N I) := Qᴴ * (starBlock S spare r N * P)

include hP hQ in
theorem body_iso : (body S spare r P Q)ᴴ * body S spare r P Q = 1 := by
  have qe : Q * Qᴴ = 1 := mul_eq_one_comm.mp hQ.unit
  rw [body,Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose,
    Matrix.mul_assoc,← Matrix.mul_assoc Q,qe,Matrix.one_mul,Matrix.conjTranspose_mul,
    Matrix.mul_assoc,← Matrix.mul_assoc (starBlock S spare r N)ᴴ,star_iso,
    Matrix.one_mul,hP.unit]

include hP hQ in
theorem body_idle : body S spare r P Q * L N I = L N I := by
  rw [body,Matrix.mul_assoc,Matrix.mul_assoc,hP.inert,starBlock,extend_idle]
  calc
    _ = Qᴴ * (Q * L N I) := by rw [hQ.inert]
    _ = _ := by rw [← Matrix.mul_assoc,hQ.unit,Matrix.one_mul]

include hP hQ in
theorem half :
    (E N I)ᴴ * body S spare r P Q * E N I +
      (E N I)ᴴ * body S spare r P Q * E N I = S.geom.matrix := by
  rw [body,← Matrix.mul_assoc,← Matrix.conjTranspose_mul,hQ.split,Matrix.mul_assoc,
    Matrix.mul_assoc,hP.split]
  ext i j
  rw [Matrix.add_apply,overlap]
  ring

def segment (pre star post : Circuit q) := pre ++ (star ++ reverse post)
def program (pre star post z w : Circuit q) := triple (segment pre star post) z w

theorem length (pre star post z w : Circuit q) :
    (program pre star post z w).length =
    3*(pre.length+star.length+post.length)+z.length+w.length := by
  simp only [program,triple_length,segment,List.length_append,reverse_length]
  omega

variable {J : Port T k q (Hall N I)} {U : Port T k q (Alphabet N I)}
    {pre star post z w : Circuit q} {η δ ε ζ ξ : ℝ}

include hP hQ in
theorem parallel
    (map : ∀ x, U x = J (action (seat (E N I) (L N I)) x))
    (hp : Runs J J pre P η) (ha : Runs J J star (starBlock S spare r N) δ)
    (hq : Runs J J post Q ε)
    (hz : Runs J J z (mark (E N I)) ζ) (hw : Runs J J w (phase (E N I) (L N I)) ξ) :
    Runs U U (program pre star post z w) (extend N S.geom.matrix) (3*(η+(δ+ε))+ζ+ξ) := by
  have a := ha.thenDo (hq.back (mul_eq_one_comm.mp hQ.unit)) (star_iso S spare r)
  have c := hp.thenDo a hP.unit
  rw [Matrix.mul_assoc] at c
  exact restricted E_iso L_iso LE_zero (body_iso S spare r cap hP hQ)
    (body_idle S spare r cap hP hQ) S.orthogonal.1 (half S spare r cap hP hQ)
    map c hz hw

end Fourier.Fmm.Square.Pulse
